"""Explicit whole-prompt serving adapter over the existing Engine model.

The service owns source restoration, private pages, handoff and cancellation.
This adapter performs one whole-prompt forward and one sampling operation; it
never calls PrefillAdder, allocates KV pages, or publishes a cache entry.
"""

from __future__ import annotations

import torch
from minisgl.engine.engine import ForwardOutput

from .executor import SelectiveRecomputeExecutor

MAX_RECOMPUTE_PROMPT = 8192


def recompute_workspace_bytes(config) -> int:
    """Validate a conservative mask/score budget before Engine prices KV pages.

    The existing FlashInfer float workspace and P/D staging have their own
    budgets. This additional reserve covers two dense mask/packed-mask stages,
    score/check-layer temporaries, indices and wrapper integer workspaces.
    It does not make activation peaks or GPU quality/performance guarantees.
    """
    enabled = getattr(config, "pd_enable_selective_recompute", False)
    if type(enabled) is not bool:
        raise ValueError("selective recompute enabled must be boolean")
    profile = getattr(config, "pd_recompute_profile", False)
    if type(profile) is not bool or (profile and not enabled):
        raise ValueError("recompute profiling requires enabled selective recompute")
    if not enabled:
        return 0
    mib = getattr(config, "pd_recompute_workspace_mib", 512)
    if type(mib) is not int or mib < 1:
        raise ValueError("recompute workspace MiB must be a positive integer")
    n = min(config.max_seq_len, MAX_RECOMPUTE_PROMPT)
    max_batch = getattr(config, "pd_recompute_max_batch_size", 4)
    batch_tokens = getattr(config, "pd_recompute_batch_tokens", 0)
    if (type(max_batch) is not int or max_batch < 1 or type(batch_tokens) is not int
            or batch_tokens < 0):
        raise ValueError("recompute batch limits must be positive count/nonnegative tokens")
    forward_tokens = getattr(config, "max_extend_tokens", n)
    if type(forward_tokens) is not int or forward_tokens < 1:
        raise ValueError("recompute prefill token budget must be positive")
    total = min(forward_tokens, batch_tokens or forward_tokens, n * max_batch)
    full, remainder = divmod(total, n)
    sum_squares = full * n * n + remainder * remainder
    model = config.model_config
    # Segmented masks can each have up to seven padding bits.
    masks = 2 * (sum_squares + (sum_squares + 7 * max_batch + 7) // 8)
    scores = 3 * total * model.num_kv_heads * model.head_dim * 4
    indices = 16 * total * 8
    minimum = masks + scores + indices + 32 * 1024**2
    budget = mib * 1024**2
    if budget < minimum:
        raise ValueError(f"recompute workspace {budget} bytes is below geometry budget {minimum}")
    return budget


class ServingRecomputeDriver:
    """Reuse a serial P Engine's weights, context, sampler and token table.

    Explicit factories are for deterministic CPU contract tests; the normal
    constructor requires CUDA, dense Qwen3, BF16, TP=1 and a physical page of
    16 tokens through SelectiveRecomputeExecutor. The worker must reserve the
    extra workspace before Engine construction. Batch execution performs one
    joint layer traversal, independently selects tokens, and samples once.
    """

    def __init__(self, scheduler, model_config, *, executor_factory=None, event_factory=None,
                 profile=False):
        engine = scheduler.engine
        if executor_factory is None:
            if (model_config.model_type != "qwen3" or model_config.is_moe
                    or model_config.architectures != ["Qwen3ForCausalLM"]
                    or model_config.rotary_config.rotary_dim != model_config.head_dim
                    or model_config.rotary_config.scaling not in (None, {})):
                raise ValueError("serving recompute supports dense Qwen3 with full unscaled RoPE")
            executor_factory = SelectiveRecomputeExecutor
        self.scheduler = scheduler
        self.executor = executor_factory(engine.model, engine.ctx, model_config)
        if type(profile) is not bool:
            raise ValueError("recompute profiling must be boolean")
        self.profile = profile
        self.executor.profile = profile
        self.last_profile = None
        self._event_factory = torch.cuda.Event if event_factory is None else event_factory
        self.last_diagnostics = {}
        self._inflight = []

    def synchronize(self) -> None:
        """Drain submitted kernels before dropping any failed-forward holds."""
        self.executor.synchronize()
        self._inflight.clear()

    def collect_profile(self, completion_event):
        """Read events/allocator peaks only after the existing batch tail fence.

        Peaks are process lifetime high-water marks; no global reset is issued.
        The caller attaches these shared batch observations to each member and
        must deduplicate by worker instance/batch sequence for aggregation.
        """
        if not self.profile or self.last_profile is None:
            return {"timings": {}, "metrics": {}}
        timings = self.last_profile.collect(completion_event)
        device = self.scheduler.engine.ctx.kv_cache.device
        metrics = {"profile_enabled": 1,
                   "gpu_lifetime_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                   "gpu_lifetime_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
        return {"timings": timings, "metrics": metrics}

    @torch.inference_mode()
    def forward_batch(self, batch, plans, *, layer_loader=None) -> ForwardOutput:
        """Execute one already allocated whole-prompt batch without page allocation.

        Every request stays REQUEST_ONLY and advances exactly once. The batch
        tail event fences sampling and token-table writes for all its rows.
        On failure, retain all row/metadata references until device drain.
        """
        plans = tuple(plans)
        count = len(batch.reqs)
        if (batch.phase != "prefill" or count < 1 or len(plans) != count
                or any(not p.enabled or not 1 <= p.prompt_length <= MAX_RECOMPUTE_PROMPT
                       for p in plans)):
            raise ValueError("serving recompute requires enabled whole-prompt batch plans")
        if any(req.cache_policy != "REQUEST_ONLY" for req in batch.reqs):
            raise ValueError("serving recompute requires REQUEST_ONLY cache identity")
        if any(req.cached_len != 0 or req.device_len != p.prompt_length
               for req, p in zip(batch.reqs, plans, strict=True)):
            raise ValueError("serving batch must contain complete private Prompts")
        if self._inflight:
            self.synchronize()
        engine = self.scheduler.engine
        output_positions = [req.device_len if req.can_decode else -1 for req in batch.reqs]
        try:
            args = engine.sampler.prepare(batch)
            loader_args = {"layer_loader": layer_loader} if layer_loader is not None else {}
            result = self.executor.forward_batch(batch, plans, **loader_args)
            self.last_profile = getattr(self.executor, "last_profile", None) if self.profile else None
            if result.logits.ndim != 2 or len(result.logits) != count:
                raise ValueError("batch executor must return one logits row per request")
            tokens_gpu = engine.sampler.sample(result.logits, args).to(torch.int32)
            tokens_cpu = tokens_gpu.to("cpu", non_blocking=True)
            pool = self.scheduler.token_pool
            rows = torch.tensor([req.table_idx for req in batch.reqs], device=pool.device,
                                dtype=torch.int64)
            positions = torch.tensor(output_positions, device=pool.device, dtype=torch.int64)
            pool[rows, positions] = tokens_gpu
            event = self._event_factory()
            event.record(engine.stream)
            for req in batch.reqs:
                req.complete_one()
            self.last_diagnostics = dict(result.diagnostics)
            return ForwardOutput(tokens_gpu, tokens_cpu, event)
        except BaseException as error:
            self._inflight.append({k: v for k, v in locals().items() if k not in ("self", "error")})
            try:
                self.synchronize()
            except BaseException as drain_error:
                error.add_note(f"serving batch drain failed: {drain_error!r}")
            raise

    @torch.inference_mode()
    def forward(self, batch, plan, *, layer_loader=None) -> ForwardOutput:
        """Forward an already allocated h=0 batch and return a fenced first token.

        The caller has populated input_ids/positions/out_loc and the Prompt's
        token-table entries. It must keep the request/pages alive until the
        returned copy event completes, then append the CPU token once. This
        method neither adds P's request to DecodeManager nor appends host IDs.
        """
        if (batch.phase != "prefill" or len(batch.reqs) != 1 or not plan.enabled
                or not 1 <= plan.prompt_length <= MAX_RECOMPUTE_PROMPT):
            raise ValueError("serving recompute requires one enabled whole-prompt plan")
        req = batch.reqs[0]
        if req.cache_policy != "REQUEST_ONLY":
            raise ValueError("serving recompute requires REQUEST_ONLY cache identity")
        if self._inflight:
            self.synchronize()
        engine = self.scheduler.engine
        output_position = req.device_len if req.can_decode else -1
        try:
            args = engine.sampler.prepare(batch)
            loader_args = {"layer_loader": layer_loader} if layer_loader is not None else {}
            result = self.executor.forward(batch, plan, **loader_args)
            tokens_gpu = engine.sampler.sample(result.logits[:1], args).to(torch.int32)
            tokens_cpu = tokens_gpu.to("cpu", non_blocking=True)
            self.scheduler.token_pool[req.table_idx, output_position] = tokens_gpu[0]
            event = self._event_factory()
            event.record(engine.stream)
            req.complete_one()
            self.last_diagnostics = dict(result.diagnostics)
            return ForwardOutput(tokens_gpu, tokens_cpu, event)
        except BaseException as error:
            self._inflight.append({k: v for k, v in locals().items() if k not in ("self", "error")})
            try:
                self.synchronize()
            except BaseException as drain_error:
                error.add_note(f"serving recompute drain failed: {drain_error!r}")
            raise
