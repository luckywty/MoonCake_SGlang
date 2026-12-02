"""Explicit single-request serving adapter over the existing Engine model.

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
    if not enabled:
        return 0
    mib = getattr(config, "pd_recompute_workspace_mib", 512)
    if type(mib) is not int or mib < 1:
        raise ValueError("recompute workspace MiB must be a positive integer")
    n = min(config.max_seq_len, MAX_RECOMPUTE_PROMPT)
    model = config.model_config
    masks = 2 * (n * n + (n * n + 7) // 8)
    scores = 3 * n * model.num_kv_heads * model.head_dim * 4
    indices = 16 * n * 8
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
    extra workspace before Engine construction. Multiple recompute requests
    are serialized; multi-request sparse batching remains a later phase.
    """

    def __init__(self, scheduler, model_config, *, executor_factory=None, event_factory=None):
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
        self._event_factory = torch.cuda.Event if event_factory is None else event_factory
        self.last_diagnostics = {}
        self._inflight = []

    def synchronize(self) -> None:
        """Drain submitted kernels before dropping any failed-forward holds."""
        self.executor.synchronize()
        self._inflight.clear()

    @torch.inference_mode()
    def forward(self, batch, plan) -> ForwardOutput:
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
            result = self.executor.forward(batch, plan)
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
