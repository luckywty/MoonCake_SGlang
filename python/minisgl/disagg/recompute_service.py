"""Opt-in, single whole-prompt fusion on the existing shared-pool service.

GPU pages are reserved exactly once and remain request-private. PoolCopyTask
owns the source DMA barrier; the independent source grant is released before
forward completion. This serial path deliberately does not implement P4 batching.
"""

from __future__ import annotations

import time

import torch
from minisgl.core import Batch, Req, SamplingParams
from minisgl.recompute.config import RecomputeConfig
from minisgl.recompute.executor import selected_count
from minisgl.recompute.reference import build_plan

from .fragment_copy import FragmentReadRelease
from .pool_handoff_copy import PoolCopyTask
from .pool_handoff_protocol import HandoffCapabilities, require_recompute_capabilities
from .recompute_protocol import RecomputeRequestPolicy
from .shared_dram_pool import SharedPage
from .transfer import TransferBackendUnavailable, TransferCapacityError


class _CompletedRead:
    """Immutable fence proof captured after PoolCopyTask observes completion."""

    def query(self):
        return True


class RecomputeServiceMixin:
    def _init_pool_recompute(self, config):
        self.recompute_enabled = config.get("selective_recompute", False)
        if type(self.recompute_enabled) is not bool:
            raise ValueError("selective_recompute must be boolean")
        self.device_identity = {"type": self.s.device.type, "index": self.s.device.index,
                                "name": str(self.s.device), "uuid": None}
        if self.recompute_enabled and self.s.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.s.device)
            self.device_identity.update(name=properties.name,
                uuid=str(properties.uuid) if getattr(properties, "uuid", None) is not None else None)
        self.recompute_workspace_bytes = config.get("recompute_workspace_bytes", 0)
        self.recompute_capabilities = HandoffCapabilities.for_recompute(self.recompute_enabled)
        if self.recompute_enabled:
            if not self.pool_handoff or self.s.layout.page_size != 16:
                raise ValueError("selective recompute requires a 16-token shared-pool handoff")
            require_recompute_capabilities(
                self.recompute_capabilities, self.dram_pool.client.call("handoff_capabilities")
            )
            if self.is_prefill and not callable(getattr(self.s, "recompute_forward", None)):
                raise ValueError("selective recompute executor is unavailable")

    def _check_recompute_request(self, value):
        if not self.recompute_enabled:
            raise ValueError("selective recompute is disabled")
        require_recompute_capabilities(self.recompute_capabilities)
        return RecomputeRequestPolicy.from_object(value)

    def _fragment_collect(self, ctx):
        result = self._pool_collect(ctx)
        return result

    def _recompute_fallback(self, ctx, reason):
        # This is only allowed before any source grant/GPU work is created.
        if getattr(ctx, "fragment_grant", None) is not None:
            raise RuntimeError("cannot silently fall back after a fragment grant")
        ctx.recompute_policy = None
        ctx.recompute_diagnostics = {"version": 1, "fallback_reason": reason}
        ctx.phase = "pool_hash"

    def _recompute_row(self, ctx):
        s, n = self.s, len(ctx.request.prompt_ids)
        future = sum(max(0, self._aligned(len(c.request.prompt_ids) + 1)
                         - self._aligned(c.allocated)) for c in self.contexts.values()
                     if c.req is not None)
        if not s.table_manager.available_size or self._aligned(n + 1) + future > s.cache_manager.available_size:
            raise TransferCapacityError("whole-prompt recompute GPU admission is busy")
        handle = s.cache_manager.prefix_cache.match_prefix(torch.empty(0, dtype=torch.int32)).cuda_handle
        s.cache_manager.lock(handle)
        row, slots = None, None
        try:
            row = s.table_manager.allocate()
            slots = s.cache_manager.reserve_import(row, n, start=0)
            req = Req(torch.tensor(ctx.request.prompt_ids, dtype=torch.int32), row, 0, 1,
                          ctx.uid, SamplingParams(max_tokens=1, ignore_eos=True), handle,
                          cache_policy="REQUEST_ONLY")
            s.token_pool[row, :n] = req.input_ids.to(s.device)
        except BaseException:
            # A partially submitted token-table copy is still GPU work.
            try:
                self._fence_failed_compute()
            except BaseException:
                ctx.req, ctx.allocated = locals().get("req"), n
                raise
            if slots is not None:
                s.cache_manager._free(slots)
            s.cache_manager.unlock(handle)
            if row is not None:
                s.table_manager.free(row)
            raise
        ctx.req, ctx.allocated = req, n
        claimed = {(p["numa_id"], p["slot_id"], p["generation"]): SharedPage.from_object(p)
                   for p in ctx.pool_plan["source_pages"]}
        items = []
        for hint, record in zip(ctx.fragment_matches, ctx.pool_plan["source_fragments"], strict=True):
            for i, page in enumerate(record["pages"]):
                items.append((claimed[page["numa_id"], page["slot_id"], page["generation"]],
                              hint.target_start + i * 16, 16))
        ctx.pool_task = PoolCopyTask(self.dram_controller, row, tuple(items))
        ctx.fragment_loading_started = time.monotonic()
        ctx.phase = "pool_fragment_loading"

    def _relocate_fragments(self, ctx):
        s = self.s
        custom = getattr(s, "recompute_relocate", None)
        if custom is not None:
            custom(ctx.req.table_idx, ctx.fragment_matches)
            return
        if s.device.type != "cuda":
            raise ValueError("CPU integration requires an explicit reference relocation adapter")
        from minisgl.recompute.runtime import rerotate_keys

        pool = s.engine.kv_cache
        for hint in ctx.fragment_matches:
            if hint.source_start == hint.target_start:
                continue
            old = torch.arange(hint.source_start, hint.source_start + hint.length, device=s.device)
            new = torch.arange(hint.target_start, hint.target_start + hint.length, device=s.device)
            slots = s.engine.page_table[ctx.req.table_idx, hint.target_start:hint.target_start + hint.length].long()
            for layer in range(s.layout.layers):
                keys = pool.k_cache(layer).flatten(0, 1)
                cache = s.engine.model.model.layers.op_list[layer].self_attn.attn.rotary._cos_sin_cache
                rotated = rerotate_keys(keys.index_select(0, slots), old, new, cache, check_positions=False)
                keys.index_copy_(0, slots, rotated)

    def _fragment_release_progress(self, ctx):
        release = getattr(ctx, "fragment_release", None)
        if release is not None and release.poll():
            release.close()
            ctx.fragment_grant = None
            ctx.fragment_release = None

    def _recompute_progress_context(self, ctx):
        self._fragment_release_progress(ctx)
        phase = ctx.phase
        if phase == "pool_fragment_lookup":
            result = self._fragment_collect(ctx)
            if result is False:
                return
            from .fragment_index import FragmentMatch

            ctx.fragment_matches = tuple(FragmentMatch.from_object(m) for m in result)
            policy = ctx.recompute_policy
            config = RecomputeConfig(enabled=True, ratio=policy.ratio, check_layer=policy.check_layer,
                                     min_hit_tokens=policy.min_hit_tokens)
            ctx.recompute_plan = build_plan(len(ctx.request.prompt_ids),
                [(m.target_start, m.target_start + m.length) for m in ctx.fragment_matches],
                config, self.s.layout.layers)
            if not ctx.recompute_plan.enabled or len(ctx.request.prompt_ids) > self.s.prefill_budget:
                self._recompute_fallback(ctx, ctx.recompute_plan.fallback_reason or "whole_prompt_budget")
                return
            self._pool_rpc(ctx, "recompute_begin", fragment_version=1,
                transfer_id=ctx.request.transfer_id, tokens=list(ctx.request.prompt_ids),
                matches=[m.to_object() for m in ctx.fragment_matches], exact_prefix_pages=[],
                preferred_numa_id=self.numa_id)
            ctx.phase = "pool_fragment_claiming"
        elif phase == "pool_fragment_claiming":
            try:
                result = self._fragment_collect(ctx)
            except ValueError:
                # A definitive rejected claim has created no ownership/DMA.
                self._recompute_fallback(ctx, "source_claim_rejected")
                return
            if result is False:
                return
            if result["status"] == "busy":
                ctx.fragment_retry_at = time.monotonic() + 0.01
                ctx.phase = "pool_fragment_retry"
            else:
                ctx.cache_policy = "REQUEST_ONLY"
                ctx.phase = "pool_recompute_row"
        elif phase == "pool_fragment_retry" and time.monotonic() >= ctx.fragment_retry_at:
            self._pool_rpc(ctx, "fragment_lookup", fragment_version=1, tokens=list(ctx.request.prompt_ids),
                           domain_id=self.shared_spec.domain_id, exact_prefix_length=0,
                           preferred_numa_id=self.numa_id)
            ctx.phase = "pool_fragment_lookup"
        elif phase == "pool_recompute_row":
            self._recompute_row(ctx)
        elif phase == "pool_fragment_loading":
            ctx.fragment_load_ms = (time.monotonic() - ctx.fragment_loading_started) * 1000
            ctx.pool_task = None  # The PoolCopyTask completion Event was observed.
            ctx.fragment_release = FragmentReadRelease(
                self.dram_pool.client, ctx.fragment_grant, _CompletedRead(),
                resources=(ctx.pool_plan["source_pages"],), executor=self.io)
            ctx.fragment_release.poll()  # Submit before re-RoPE and forward.
            ctx.phase = "pool_recompute_ready"
        elif phase == "pool_recompute_ready":
            ctx.phase = "pool_recompute_computing"
            forward_started = time.monotonic()
            try:
                self._relocate_fragments(ctx)
                n, req = len(ctx.request.prompt_ids), ctx.req
                batch = Batch([req], "prefill")
                batch.padded_reqs = [req]
                batch.input_ids = req.input_ids.to(self.s.device)
                batch.positions = torch.arange(n, dtype=torch.int32, device=self.s.device)
                batch.out_loc = self.s.engine.page_table[req.table_idx, :n]
                output = self.s.recompute_forward(batch, ctx.recompute_plan)
                self._wait_compute(output.copy_done_event)
                self.s.decode_manager.remove_req(req)
                ctx.recompute_diagnostics = {"version": 1, "metrics": {
                    "matched_tokens": len(ctx.recompute_plan.reused_positions),
                    "selected_tokens": selected_count(ctx.recompute_plan),
                    "relocated_matches": sum(m.source_start != m.target_start for m in ctx.fragment_matches),
                    "ratio": ctx.recompute_policy.ratio}, "timings": {
                    "source_restore_ms": ctx.fragment_load_ms,
                    "relocate_forward_sample_ms": (time.monotonic() - forward_started) * 1000}}
                self._prefill_result(ctx, req, output.next_tokens_cpu[:1])
            except BaseException:
                self._fence_failed_compute()
                raise

    def _fragment_can_free(self, ctx):
        if getattr(ctx, "fragment_grant", None) is None:
            return True
        if getattr(ctx, "fragment_release", None) is None:
            ctx.fragment_release = FragmentReadRelease(
                self.dram_pool.client, ctx.fragment_grant, _CompletedRead(), executor=self.io)
        self._fragment_release_progress(ctx)
        return ctx.fragment_grant is None
