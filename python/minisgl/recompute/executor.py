"""Isolated TP=1, eager, whole-prompt Qwen3 execution.

The P1 benchmark and opt-in serving drivers explicitly borrow one model,
context and private KV slots. Source material can be restored before execution
or supplied by a per-layer loader during ``forward`` and ``forward_batch``.
The executor never mutates a serving Batch or Req in place.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import minisgl.core as core
from minisgl.core import Batch, Context

from .types import LayerKV, RecomputePlan, RequestCachePolicy


@dataclass(frozen=True)
class ExecutionResult:
    logits: torch.Tensor
    selected_positions: torch.Tensor
    cache_policy: RequestCachePolicy
    # Single-request methods retain tuple[LayerKV, ...]; forward_batch groups
    # optional validation snapshots by request before the per-layer tuple.
    layer_kv: tuple[LayerKV, ...] | tuple[tuple[LayerKV, ...], ...] | None
    diagnostics: dict[str, Any]


def make_stage_batch(
    batch: Batch,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    *,
    metadata=None,
    input_ids: torch.Tensor | None = None,
) -> Batch:
    """Create a new Batch view without modifying the original Batch/Reqs."""
    if positions.ndim != 1 or out_loc.ndim != 1 or len(positions) != len(out_loc):
        raise ValueError("stage positions and output slots must be equal-length vectors")
    view = Batch(reqs=list(batch.reqs), phase="prefill")
    view.padded_reqs = list(getattr(batch, "padded_reqs", batch.reqs))
    view.positions = positions
    view.out_loc = out_loc
    view.input_ids = batch.input_ids if input_ids is None else input_ids
    if metadata is not None:
        view.attn_metadata = metadata
    return view


@contextmanager
def bind_stage_context(ctx: Context, batch: Batch, backend=None):
    """Temporarily bind a distinct Context; always restore the exact prior one.

    This helper requires a serial Engine owner, including the opt-in P3
    single-request driver. It is not a concurrent context mechanism. Resources
    are borrowed, but the original Context's Batch binding is never changed.
    """
    previous = core.get_global_ctx()
    view = Context(page_size=ctx.page_size)
    for name in ("page_table", "kv_cache", "moe_backend"):
        if hasattr(ctx, name):
            setattr(view, name, getattr(ctx, name))
    view.attn_backend = ctx.attn_backend if backend is None else backend
    view._batch = batch
    core._GLOBAL_CTX = view
    try:
        yield view
    finally:
        core._GLOBAL_CTX = previous


def selected_count(plan: RecomputePlan) -> int:
    if not plan.enabled:
        return plan.prompt_length
    optional = len(plan.optional_positions)
    count = min(optional, max(1, math.floor(optional * plan.ratio))) if optional else 0
    return len(plan.mandatory_positions) + count


def select_positions_from_scores(plan: RecomputePlan, scores: torch.Tensor) -> torch.Tensor:
    """Rank optional scores stably; sorted original positions break ties.

    ``scores`` contains exactly the optional positions, in the plan's order.
    Selection remains on its input device. The one finite-check scalar sync
    is included in prototype TTFT; no selected indices are copied to CPU.
    """
    if (
        scores.ndim != 1 or len(scores) != len(plan.optional_positions)
        or not scores.is_floating_point()
    ):
        raise ValueError("one floating score per optional position is required")
    if not plan.enabled:
        return torch.arange(plan.prompt_length, dtype=torch.int64, device=scores.device)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("non-finite check-layer KV deviation")
    device = scores.device
    mandatory = torch.tensor(plan.mandatory_positions, dtype=torch.int64, device=device)
    optional = torch.tensor(plan.optional_positions, dtype=torch.int64, device=device)
    count = selected_count(plan) - len(plan.mandatory_positions)
    ranking = torch.argsort(scores, descending=True, stable=True)
    return torch.cat((mandatory, optional[ranking[:count]])).sort().values


class SelectiveRecomputeExecutor:
    """Reuse one already loaded Qwen3 model and its private MHA KV pool.

    The explicit backend factory is a CPU test seam. The normal constructor
    requires the actual CUDA/Qwen3/TP=1 environment. Exact prefixes and chunked
    prefill are deliberately rejected. Joint batches keep independent plans,
    private slots and original-position causal attention for each request.
    """

    def __init__(self, model, ctx, model_config, *, backend_factory=None):
        if backend_factory is None:
            from minisgl.distributed import get_tp_info
            from .attention import RecomputeAttentionBackend

            if ctx.kv_cache.device.type != "cuda" or get_tp_info().size != 1:
                raise ValueError("P1 requires CUDA and TP=1")
            if ctx.page_size != 16:
                raise ValueError("P1 keeps the physical 16-token page contract")
            if model_config.model_type != "qwen3":
                raise ValueError("P1 supports the dense Qwen3 model only")
            if ctx.kv_cache.dtype != torch.bfloat16:
                raise ValueError("P1 GPU quality/performance baseline requires BF16")
            backend_factory = RecomputeAttentionBackend
        self.model = model
        self.ctx = ctx
        self.config = model_config
        self.backend = backend_factory(ctx, model_config)
        # One private request occupies this offline pool at a time. Borrowed
        # or externally restored KV cannot be certified exact; only a fresh
        # complete accurate Prompt establishes that identity. Suffix results
        # remain request-only, including after an apparently accurate prefix.
        self._cache_policy = RequestCachePolicy.REQUEST_ONLY
        self._inflight: list[dict[str, Any]] = []
        self.profile = False
        self.last_profile = None

    def _retain_failed_state(self, state: dict[str, Any]) -> None:
        # Keep explicit ownership, independent of whether the caller retains
        # an exception traceback. Batch objects own stage metadata and planner
        # inputs; locals own any current hidden/QKV or capture destinations.
        self._inflight.append({
            name: value for name, value in state.items() if name not in ("self", "error")
        })

    def synchronize(self) -> None:
        """Drain all submitted GPU work before releasing quarantined objects."""
        self.backend.synchronize()
        self._inflight.clear()

    def _ensure_recovered(self) -> None:
        if self._inflight:
            # Never submit a new request into storage whose prior DMA/kernel
            # completion barrier failed. A repeated failure preserves holds.
            self.synchronize()

    def _validate_batch(self, batch, *, whole_prompt: bool = True) -> int:
        if batch.phase != "prefill" or len(batch.reqs) != 1:
            raise ValueError("P1 requires one whole-prompt prefill request")
        if len(getattr(batch, "padded_reqs", batch.reqs)) != 1:
            raise ValueError("P1 eager prototype does not accept padded dummy requests")
        req = batch.reqs[0]
        if whole_prompt and req.cached_len != 0:
            raise ValueError("P1 prototype does not support an exact cached prefix")
        n, rows = req.device_len, len(batch.input_ids)
        if n < 1 or not 0 <= req.cached_len < n or rows != n - req.cached_len:
            raise ValueError("P1 batch must contain the entire uncached suffix")
        for tensor in (batch.input_ids, batch.positions, batch.out_loc):
            if (
                tensor.ndim != 1 or len(tensor) != rows
                or tensor.device != self.ctx.kv_cache.device
                or tensor.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("invalid P1 batch tensor geometry or device")
        expected = torch.arange(req.cached_len, n, device=batch.positions.device)
        if not torch.equal(batch.positions, expected):
            raise ValueError("P1 batch must preserve contiguous original positions")
        return n

    @staticmethod
    def _validate_plan(plan: RecomputePlan, n: int) -> None:
        if plan.prompt_length != n or plan.exact_prefix_length != 0:
            raise ValueError("P1 plan must cover a complete Prompt without an exact prefix")
        if not math.isfinite(plan.ratio) or not 0 < plan.ratio <= 1:
            raise ValueError("invalid recompute ratio")
        m, r = plan.mandatory_positions, plan.optional_positions
        if (
            tuple(sorted(set(m))) != m or tuple(sorted(set(r))) != r
            or set(m) & set(r) or set(m) | set(r) != set(range(n))
            or not set(r).issubset(plan.reused_positions)
            or n - 1 not in m
        ):
            raise ValueError("invalid mandatory/optional position partition")

    def _snapshot(self, batch, capture_kv: bool):
        if not capture_kv:
            return None
        try:
            req = batch.reqs[0]
            slots = self.ctx.page_table[req.table_idx, : req.device_len].to(torch.int64)
            result = []
            for layer in range(self.config.num_layers):
                tensors = []
                for source in (self.ctx.kv_cache.k_cache(layer), self.ctx.kv_cache.v_cache(layer)):
                    flat = source.view(-1, source.shape[-2], source.shape[-1])
                    gathered = flat.index_select(0, slots)
                    destination = torch.empty(
                        gathered.shape, dtype=gathered.dtype, device="cpu"
                    )
                    tensors.append(destination)
                    destination.copy_(gathered)
                result.append(LayerKV(*tensors))
        except BaseException:
            self._retain_failed_state(locals())
            raise
        return tuple(result)

    def _drain_on_error(self, error: BaseException) -> None:
        try:
            self.synchronize()
        except BaseException as drain_error:
            error.add_note(f"P1 GPU drain also failed: {drain_error!r}")

    @torch.inference_mode()
    def full_forward(self, batch, *, capture_kv: bool = False) -> ExecutionResult:
        """Run the unchanged accurate model path, without advancing the Req."""
        self._ensure_recovered()
        self._validate_batch(batch, whole_prompt=False)
        rows = len(batch.input_ids)
        stage = make_stage_batch(batch, batch.positions, batch.out_loc)
        try:
            with bind_stage_context(self.ctx, stage):
                self.ctx.attn_backend.prepare_metadata(stage)
                logits = self.model.forward()
            snapshots = self._snapshot(batch, capture_kv)
        except BaseException as error:
            self._cache_policy = RequestCachePolicy.REQUEST_ONLY
            self._retain_failed_state(locals())
            self._drain_on_error(error)
            raise
        if batch.reqs[0].cached_len == 0:
            self._cache_policy = RequestCachePolicy.EXACT
        else:
            # The standalone driver may restore an external KV snapshot into
            # the borrowed pool between calls. A tensor shape or the previous
            # forward's identity cannot certify that restored prefix. Keep
            # every suffix result request-only in this h=0 prototype.
            self._cache_policy = RequestCachePolicy.REQUEST_ONLY
        return ExecutionResult(
            logits, batch.positions.to(torch.int64), self._cache_policy, snapshots,
            {"selected_count": rows,
             "query_rows_by_layer": (rows,) * self.config.num_layers,
             "kv_write_rows_by_layer": (rows,) * self.config.num_layers},
        )

    @torch.inference_mode()
    def forward(self, batch, plan: RecomputePlan, *, capture_kv: bool = False,
                layer_loader=None) -> ExecutionResult:
        self._ensure_recovered()
        n = self._validate_batch(batch)
        self._validate_plan(plan, n)
        if not plan.enabled:
            result = self.full_forward(batch, capture_kv=capture_kv)
            result.diagnostics["fallback_reason"] = plan.fallback_reason
            return result
        if not 1 <= plan.check_layer < self.config.num_layers:
            raise ValueError("invalid P1 check layer")
        self._cache_policy = RequestCachePolicy.REQUEST_ONLY
        pool = self.ctx.kv_cache
        full_slots = batch.out_loc
        device = full_slots.device
        optional = torch.tensor(plan.optional_positions, dtype=torch.int64, device=device)
        dense = make_stage_batch(batch, batch.positions, full_slots)
        dense_plans = getattr(self.backend, "plan_count", 0)
        selected = batch.positions.to(torch.int64)
        query_counts, write_counts = [], []
        try:
            self.backend.prepare(dense, context_length=n, full_indices=full_slots, sparse=False)
            with bind_stage_context(self.ctx, dense, self.backend):
                x = self.model.model.embed_tokens.forward(dense.input_ids)
                residual = None
                for layer_id in range(plan.check_layer):
                    if layer_loader is not None:
                        layer_loader.before_layer(layer_id)
                    x, residual = self.model.model.layers.op_list[layer_id].forward(x, residual)
                    if layer_loader is not None:
                        layer_loader.after_layer(layer_id)
                    query_counts.append(n)
                    write_counts.append(n)
                if layer_loader is not None:
                    layer_loader.before_layer(plan.check_layer)
                layer = self.model.model.layers.op_list[plan.check_layer]
                x, residual = layer.input_layernorm.forward(x, residual)
                attention = layer.self_attn
                op = attention.attn
                qkv = attention.qkv_proj.forward(x)
                q, k, v = qkv.split(
                    [op.qo_attn_dim, op.kv_attn_dim, op.kv_attn_dim], dim=-1
                )
                if op.q_norm is not None:
                    op.q_norm.forward_inplace(q.view(-1, op.num_qo_heads, op.head_dim))
                if op.k_norm is not None:
                    op.k_norm.forward_inplace(k.view(-1, op.num_kv_heads, op.head_dim))
                q, k = op.rotary.forward(dense.positions, q, k)
                fresh_k = k.view(n, op.num_kv_heads, op.head_dim)
                # Gather loaded K BEFORE the full check-layer store overwrites it.
                stored = pool.k_cache(plan.check_layer)
                stored = stored.view(-1, stored.shape[-2], stored.shape[-1])
                source_slots = full_slots.index_select(0, optional).to(torch.int64)
                old_k = stored.index_select(0, source_slots)
                scores = (
                    fresh_k.index_select(0, optional).float() - old_k.float()
                ).square().sum(dim=(1, 2))
                selected = select_positions_from_scores(plan, scores)
                pool.store_kv(k, v, full_slots, plan.check_layer)
                write_counts.append(n)
                q = q.view(n, op.num_qo_heads, op.head_dim).index_select(0, selected)
                residual = residual.index_select(0, selected)
                # Only compact Q/residual survive into the sparse stage. All
                # writes are ordered on the same stream before reuse/free.
                del qkv, k, v, fresh_k, stored, source_slots, old_k, scores, x
            sparse = make_stage_batch(
                batch,
                batch.positions.index_select(0, selected),
                full_slots.index_select(0, selected),
                input_ids=batch.input_ids.index_select(0, selected),
            )
            self.backend.prepare(sparse, context_length=n, full_indices=full_slots, sparse=True)
            with bind_stage_context(self.ctx, sparse, self.backend):
                o = self.backend.run(q, plan.check_layer, sparse)
                x = attention.o_proj.forward(o.reshape(len(selected), op.qo_attn_dim))
                x, residual = layer.post_attention_layernorm.forward(x, residual)
                x = layer.mlp.forward(x)
                if layer_loader is not None:
                    layer_loader.after_layer(plan.check_layer)
                query_counts.append(len(selected))
                for layer_id in range(plan.check_layer + 1, self.config.num_layers):
                    if layer_loader is not None:
                        layer_loader.before_layer(layer_id)
                    x, residual = self.model.model.layers.op_list[layer_id].forward(x, residual)
                    if layer_loader is not None:
                        layer_loader.after_layer(layer_id)
                    query_counts.append(len(selected))
                    write_counts.append(len(selected))
                x = self.model.model.norm.forward(x, residual)[0]
                logits = self.model.lm_head.forward(x)
            snapshots = self._snapshot(batch, capture_kv)
        except BaseException as error:
            self._retain_failed_state(locals())
            self._drain_on_error(error)
            raise
        return ExecutionResult(
            logits, selected, RequestCachePolicy.REQUEST_ONLY, snapshots,
            {"selected_count": len(selected), "query_rows_by_layer": tuple(query_counts),
             "kv_write_rows_by_layer": tuple(write_counts),
             "stage_plan_calls": getattr(self.backend, "plan_count", 0) - dense_plans,
             "score_finite_check_host_sync": True},
        )

    def _validate_joint_batch(self, batch, plans):
        plans = tuple(plans)
        if (batch.phase != "prefill" or not batch.reqs or len(plans) != len(batch.reqs)
                or len(getattr(batch, "padded_reqs", batch.reqs)) != len(batch.reqs)
                or len({req.table_idx for req in batch.reqs}) != len(batch.reqs)):
            raise ValueError("joint recompute needs one complete plan per distinct request row")
        lengths = tuple(req.device_len for req in batch.reqs)
        if any(req.cached_len != 0 or n < 1 for req, n in zip(batch.reqs, lengths, strict=True)):
            raise ValueError("joint recompute supports only whole Prompts with h=0")
        total = sum(lengths)
        for tensor in (batch.input_ids, batch.positions, batch.out_loc):
            if (tensor.ndim != 1 or len(tensor) != total
                    or tensor.device != self.ctx.kv_cache.device
                    or tensor.dtype not in (torch.int32, torch.int64)):
                raise ValueError("invalid joint recompute batch tensors")
        if len(torch.unique(batch.out_loc)) != total:
            raise ValueError("joint recompute requests must own disjoint private GPU slots")
        offset = 0
        for plan, n in zip(plans, lengths, strict=True):
            self._validate_plan(plan, n)
            if not plan.enabled or not 1 <= plan.check_layer < self.config.num_layers:
                raise ValueError("joint recompute requires enabled supported plans")
            if plan.check_layer != plans[0].check_layer:
                raise ValueError("joint recompute requests must share the check layer")
            if not torch.equal(batch.positions[offset:offset + n],
                               torch.arange(n, device=batch.positions.device)):
                raise ValueError("joint recompute positions must restart for each request")
            offset += n
        return plans, lengths

    @torch.inference_mode()
    def forward_batch(self, batch, plans, *, capture_kv: bool = False,
                      layer_loader=None) -> ExecutionResult:
        """Execute a genuine ragged whole-Prompt batch with independent selections.

        QKV/projection/MLP invocations span the combined token rows once per
        layer. Only scoring and selection metadata are segmented per request;
        the attention backend enforces separate KV ranges and original-position
        causal masks. Returned selected_positions indexes the dense batch rows.
        No Req or caller Batch is advanced or mutated by this executor.
        """
        self._ensure_recovered()
        self.last_profile = None
        plans, lengths = self._validate_joint_batch(batch, plans)
        if not callable(getattr(self.backend, "prepare_batch", None)):
            raise ValueError("attention backend does not support joint recompute")
        self._cache_policy = RequestCachePolicy.REQUEST_ONLY
        check_layer = plans[0].check_layer
        pool, full_slots = self.ctx.kv_cache, batch.out_loc
        device, total = full_slots.device, sum(lengths)
        optional_parts, offset = [], 0
        for plan, n in zip(plans, lengths, strict=True):
            optional_parts.append(torch.tensor(plan.optional_positions, dtype=torch.int64,
                                                device=device) + offset)
            offset += n
        optional = torch.cat(optional_parts)
        dense = make_stage_batch(batch, batch.positions, full_slots)
        initial_plans = getattr(self.backend, "plan_count", 0)
        profile = None
        if self.profile:
            from .profiling import StageProfiler

            profile = self.last_profile = StageProfiler(enabled=True)
        try:
            if profile:
                profile.start("dense_plan")
            self.backend.prepare_batch(dense, context_lengths=lengths, full_indices=full_slots,
                                       query_lengths=lengths, sparse=False)
            if profile:
                profile.stop("dense_plan")
                profile.start("early_layers")
            with bind_stage_context(self.ctx, dense, self.backend):
                x = self.model.model.embed_tokens.forward(dense.input_ids)
                residual = None
                for layer_id in range(check_layer):
                    if layer_loader is not None:
                        layer_loader.before_layer(layer_id)
                    x, residual = self.model.model.layers.op_list[layer_id].forward(x, residual)
                    if layer_loader is not None:
                        layer_loader.after_layer(layer_id)
                if profile:
                    profile.stop("early_layers")
                    profile.start("check_qkv")
                if layer_loader is not None:
                    layer_loader.before_layer(check_layer)
                layer = self.model.model.layers.op_list[check_layer]
                x, residual = layer.input_layernorm.forward(x, residual)
                attention, op = layer.self_attn, layer.self_attn.attn
                qkv = attention.qkv_proj.forward(x)
                q, k, v = qkv.split([op.qo_attn_dim, op.kv_attn_dim, op.kv_attn_dim], -1)
                if op.q_norm is not None:
                    op.q_norm.forward_inplace(q.view(-1, op.num_qo_heads, op.head_dim))
                if op.k_norm is not None:
                    op.k_norm.forward_inplace(k.view(-1, op.num_kv_heads, op.head_dim))
                q, k = op.rotary.forward(dense.positions, q, k)
                if profile:
                    profile.stop("check_qkv")
                    profile.start("score_select_write")
                fresh_k = k.view(total, op.num_kv_heads, op.head_dim)
                stored = pool.k_cache(check_layer)
                stored = stored.view(-1, stored.shape[-2], stored.shape[-1])
                source_slots = full_slots.index_select(0, optional).long()
                old_k = stored.index_select(0, source_slots)
                scores = (fresh_k.index_select(0, optional).float() - old_k.float()).square().sum((1, 2))
                selected_parts, dense_offset, score_offset = [], 0, 0
                for plan, n in zip(plans, lengths, strict=True):
                    count = len(plan.optional_positions)
                    chosen = select_positions_from_scores(plan, scores[score_offset:score_offset + count])
                    selected_parts.append(chosen + dense_offset)
                    score_offset += count
                    dense_offset += n
                selected = torch.cat(selected_parts)
                query_lengths = tuple(len(part) for part in selected_parts)
                # Both early and check layers publish full fresh private K/V.
                pool.store_kv(k, v, full_slots, check_layer)
                q = q.view(total, op.num_qo_heads, op.head_dim).index_select(0, selected)
                residual = residual.index_select(0, selected)
                del qkv, k, v, fresh_k, stored, source_slots, old_k, scores, x
                if profile:
                    profile.stop("score_select_write")
            sparse = make_stage_batch(
                batch, batch.positions.index_select(0, selected), full_slots.index_select(0, selected),
                input_ids=batch.input_ids.index_select(0, selected),
            )
            if profile:
                profile.start("sparse_plan")
            self.backend.prepare_batch(sparse, context_lengths=lengths, full_indices=full_slots,
                                       query_lengths=query_lengths, sparse=True)
            if profile:
                profile.stop("sparse_plan")
                profile.start("sparse_layers_head")
            with bind_stage_context(self.ctx, sparse, self.backend):
                o = self.backend.run(q, check_layer, sparse)
                x = attention.o_proj.forward(o.reshape(len(selected), op.qo_attn_dim))
                x, residual = layer.post_attention_layernorm.forward(x, residual)
                x = layer.mlp.forward(x)
                if layer_loader is not None:
                    layer_loader.after_layer(check_layer)
                for layer_id in range(check_layer + 1, self.config.num_layers):
                    if layer_loader is not None:
                        layer_loader.before_layer(layer_id)
                    x, residual = self.model.model.layers.op_list[layer_id].forward(x, residual)
                    if layer_loader is not None:
                        layer_loader.after_layer(layer_id)
                x = self.model.model.norm.forward(x, residual)[0]
                logits = self.model.lm_head.forward(x)
            if profile:
                profile.stop("sparse_layers_head")
            snapshots = None
            if capture_kv:
                snapshots = tuple(self._snapshot(Batch([req], "prefill"), True) for req in batch.reqs)
        except BaseException as error:
            self._retain_failed_state(locals())
            self._drain_on_error(error)
            raise
        per_request = tuple({
            "selected_count": count,
            "query_rows_by_layer": (n,) * check_layer + (count,) * (self.config.num_layers - check_layer),
            "kv_write_rows_by_layer": (n,) * (check_layer + 1)
                + (count,) * (self.config.num_layers - check_layer - 1),
        } for n, count in zip(lengths, query_lengths, strict=True))
        return ExecutionResult(logits, selected, RequestCachePolicy.REQUEST_ONLY, snapshots, {
            "batch_size": len(plans), "selected_count": len(selected), "per_request": per_request,
            "stage_plan_calls": getattr(self.backend, "plan_count", 0) - initial_plans,
            "score_finite_check_host_sync": True,
        })
