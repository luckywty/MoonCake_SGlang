"""Deterministic CPU oracle for P0, without a serving Context or CUDA imports.

This small GQA/RMSNorm/RoPE/SwiGLU model checks the algorithm's contracts; it
does not load Qwen weights or predict Qwen quality or GPU performance. Material
keys must already be in target-position coordinates. There is no source index,
DMA, page allocator, production integration, or mutable global batch here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import torch
import torch.nn.functional as F

from .config import RecomputeConfig
from .types import LayerKV, RecomputePlan, ReferenceResult, RequestCachePolicy


@dataclass(frozen=True)
class _LayerWeights:
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    output: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor


@dataclass(frozen=True)
class ReferenceModel:
    """CPU-only mathematical fixture with independent, seeded weights."""

    embedding: torch.Tensor
    layers: tuple[_LayerWeights, ...]
    lm_head: torch.Tensor
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rms_epsilon: float = 1e-6
    rope_base: float = 10000.0

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def hidden_size(self) -> int:
        return self.embedding.shape[1]

    @property
    def vocab_size(self) -> int:
        return self.embedding.shape[0]


def make_reference_model(
    seed: int = 0,
    num_layers: int = 3,
    hidden_size: int = 16,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 4,
    intermediate_size: int = 24,
    vocab_size: int = 64,
    dtype: torch.dtype = torch.float64,
) -> ReferenceModel:
    """Create a tiny CPU model without touching the global RNG or model files.

    Raises ValueError on unsupported dtype, head geometry or nonpositive sizes.
    Float64 is the default so full-selection comparisons can be stringent.
    """
    sizes = (num_layers, hidden_size, num_q_heads, num_kv_heads, head_dim,
             intermediate_size, vocab_size)
    if any(type(v) is not int or v < 1 for v in sizes) or type(seed) is not int:
        raise ValueError("model dimensions must be positive integers and seed an integer")
    if (
        hidden_size != num_q_heads * head_dim
        or num_q_heads % num_kv_heads
        or head_dim % 2
        or dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("unsupported CPU model dtype or GQA/RoPE geometry")
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def weight(rows: int, columns: int) -> torch.Tensor:
        return torch.randn(
            rows, columns, generator=generator, dtype=dtype, device="cpu"
        ) / math.sqrt(rows)

    embedding = weight(vocab_size, hidden_size)
    layers = tuple(
        _LayerWeights(
            weight(hidden_size, hidden_size),
            weight(hidden_size, num_kv_heads * head_dim),
            weight(hidden_size, num_kv_heads * head_dim),
            weight(hidden_size, hidden_size),
            weight(hidden_size, intermediate_size),
            weight(hidden_size, intermediate_size),
            weight(intermediate_size, hidden_size),
        )
        for _ in range(num_layers)
    )
    return ReferenceModel(
        embedding, layers, weight(hidden_size, vocab_size), num_q_heads, num_kv_heads, head_dim
    )


def build_plan(
    prompt_length: int,
    hit_ranges: Sequence[tuple[int, int]],
    config: RecomputeConfig,
    num_layers: int,
    exact_prefix_length: int = 0,
) -> RecomputePlan:
    """Resolve target coverage, mandatory tokens and a bounded fallback decision.

    Ranges are half-open target positions, not an assertion that source KV
    exists. The P0 executor accepts page-sized synthetic material; catalog
    registration of non-overlapping 256-token fragments is reserved for P2.
    Unaligned valid ranges fall back; reversed/out-of-bounds ranges raise.
    The exact prefix must be page aligned and leave the last Prompt token.
    """
    if type(prompt_length) is not int or prompt_length < 1:
        raise ValueError("prompt_length must be positive")
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be positive")
    if (
        type(exact_prefix_length) is not int
        or not 0 <= exact_prefix_length < prompt_length
        or exact_prefix_length % config.page_size
    ):
        raise ValueError("exact prefix must be page aligned and exclude the last token")
    covered: set[int] = set()
    aligned = True
    for bounds in hit_ranges:
        if len(bounds) != 2:
            raise ValueError("a hit range needs start and end")
        start, end = bounds
        if (
            type(start) is not int or type(end) is not int
            or not 0 <= start < end <= prompt_length
        ):
            raise ValueError("hit range is reversed or outside the Prompt")
        aligned &= start % config.page_size == 0 and (end - start) % config.page_size == 0
        covered.update(range(max(start, exact_prefix_length), end))
    universe = set(range(exact_prefix_length, prompt_length))
    mandatory = universe - covered | {prompt_length - 1}
    optional = covered - mandatory
    reason = None
    if not config.enabled:
        reason = "disabled"
    elif config.check_layer >= num_layers:
        reason = "unsupported_check_layer"
    elif prompt_length > config.max_prompt_tokens:
        reason = "prompt_too_long"
    elif not aligned:
        reason = "unaligned_match"
    elif len(covered) < config.min_hit_tokens:
        reason = "insufficient_hits"
    return RecomputePlan(
        reason is None, reason, prompt_length, exact_prefix_length,
        tuple(sorted(covered)), tuple(sorted(mandatory)), tuple(sorted(optional)),
        config.check_layer, float(config.ratio),
    )


def select_positions(plan: RecomputePlan, scores: torch.Tensor) -> tuple[int, ...]:
    """Select mandatory tokens plus optional top-k, ties by original position.

    Scores have one CPU floating entry per Prompt token. Only optional entries
    are ranked; values at holes or the last mandatory token never cost budget.
    A disabled plan selects a complete fresh prefill for accurate fallback.
    """
    if (
        scores.device.type != "cpu" or scores.ndim != 1
        or len(scores) != plan.prompt_length or not scores.is_floating_point()
    ):
        raise ValueError("scores must be a CPU floating Prompt-sized vector")
    if not plan.enabled:
        return tuple(range(plan.prompt_length))
    optional = plan.optional_positions
    if optional and not torch.isfinite(scores[list(optional)]).all():
        raise ValueError("optional scores must be finite")
    count = min(len(optional), max(1, math.floor(len(optional) * plan.ratio))) if optional else 0
    ranked = sorted(optional, key=lambda p: (-float(scores[p]), p))
    return tuple(sorted(set(plan.mandatory_positions).union(ranked[:count])))


def causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_positions: torch.Tensor,
) -> torch.Tensor:
    """Compute CPU GQA with exactly allowed(p, j) = (j <= p).

    Q is [M,Hq,D], K/V [N,Hkv,D]; positions are original integer positions,
    not compact row numbers. Future K/V never enter a row's softmax. Inputs
    are read-only. This dense oracle deliberately favors clarity over speed.
    """
    if any(t.device.type != "cpu" for t in (query, key, value, query_positions)):
        raise ValueError("the reference accepts CPU tensors only")
    if (
        query.ndim != 3 or key.ndim != 3 or value.shape != key.shape
        or query.shape[0] < 1 or key.shape[0] < 1
        or key.shape[1] < 1 or query.shape[1] < 1
        or query.shape[1] % key.shape[1] or query.shape[2] != key.shape[2]
        or query.shape[2] < 1
        or query.dtype not in (torch.float32, torch.float64)
        or query.dtype != key.dtype or key.dtype != value.dtype
    ):
        raise ValueError("invalid CPU attention shape, dtype or GQA geometry")
    if (
        query_positions.ndim != 1 or len(query_positions) != len(query)
        or query_positions.dtype not in (torch.int32, torch.int64)
        or torch.any(query_positions < 0) or torch.any(query_positions >= len(key))
    ):
        raise ValueError("query_positions must name valid original token positions")
    repeats = query.shape[1] // key.shape[1]
    keys = key.repeat_interleave(repeats, dim=1).transpose(0, 1)
    values = value.repeat_interleave(repeats, dim=1).transpose(0, 1)
    logits = query.transpose(0, 1) @ keys.transpose(1, 2) / math.sqrt(query.shape[-1])
    allowed = torch.arange(len(key), device="cpu")[None, :] <= query_positions[:, None]
    probabilities = torch.softmax(logits.masked_fill(~allowed[None], -torch.inf), dim=-1)
    return (probabilities @ values).transpose(0, 1).contiguous()


def _norm(hidden: torch.Tensor, epsilon: float) -> torch.Tensor:
    return hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + epsilon)


def _rope(tensor: torch.Tensor, positions: torch.Tensor, base: float) -> torch.Tensor:
    dim = tensor.shape[-1]
    frequencies = base ** (
        -torch.arange(0, dim, 2, dtype=tensor.dtype, device="cpu") / dim
    )
    angles = positions.to(tensor.dtype)[:, None] * frequencies[None]
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    first, second = tensor.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


def _tokens(model: ReferenceModel, token_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
    if isinstance(token_ids, torch.Tensor):
        if token_ids.device.type != "cpu" or token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("token IDs must be CPU integer tensors")
        ids = token_ids.detach().clone().to(torch.int64)
    else:
        if any(type(v) is not int for v in token_ids):
            raise ValueError("token IDs must be integers")
        ids = torch.tensor(token_ids, dtype=torch.int64, device="cpu")
    if ids.ndim != 1 or len(ids) == 0 or torch.any(ids < 0) or torch.any(ids >= model.vocab_size):
        raise ValueError("token IDs must be a nonempty in-vocabulary vector")
    tensors = [model.embedding, model.lm_head]
    for layer in model.layers:
        tensors.extend(vars(layer).values())
    if any(t.device.type != "cpu" for t in tensors):
        raise ValueError("reference model weights must be on CPU")
    return ids


def _validate_material(model: ReferenceModel, material: Sequence[LayerKV], n: int) -> None:
    if len(material) != model.num_layers:
        raise ValueError("one material KV pair per layer is required")
    for layer in material:
        if not isinstance(layer, LayerKV):
            raise ValueError("material must contain LayerKV pairs")
        for tensor in (layer.key, layer.value):
            if (
                tensor.device.type != "cpu" or tensor.dtype != model.embedding.dtype
                or tensor.shape != (n, model.num_kv_heads, model.head_dim)
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError("material KV has an invalid CPU shape, dtype or value")


def _execute(
    model: ReferenceModel,
    ids: torch.Tensor,
    material: Sequence[LayerKV] | None,
    plan: RecomputePlan | None,
) -> ReferenceResult:
    fused = plan is not None and plan.enabled
    prefix = plan.exact_prefix_length if fused else 0
    positions = tuple(range(prefix, len(ids)))
    hidden = model.embedding[ids[prefix:]].clone()
    selected = positions
    kvs, query_trace, write_trace = [], [], []
    for layer_id, weights in enumerate(model.layers):
        pos = torch.tensor(positions, dtype=torch.int64, device="cpu")
        normal = _norm(hidden, model.rms_epsilon)
        q = (normal @ weights.query).reshape(-1, model.num_q_heads, model.head_dim)
        k = (normal @ weights.key).reshape(-1, model.num_kv_heads, model.head_dim)
        v = (normal @ weights.value).reshape(-1, model.num_kv_heads, model.head_dim)
        q = _rope(_norm(q, model.rms_epsilon), pos, model.rope_base)
        k = _rope(_norm(k, model.rms_epsilon), pos, model.rope_base)
        if fused:
            loaded = material[layer_id]
            key, value = loaded.key.clone(), loaded.value.clone()
        else:
            key = k.new_empty(len(ids), model.num_kv_heads, model.head_dim)
            value = v.new_empty(key.shape)
        check = fused and layer_id == plan.check_layer
        if check:
            # Score BEFORE full writes replace old K. Holes never enter ranking.
            scores = torch.zeros(len(ids), dtype=torch.float32, device="cpu")
            optional = torch.tensor(plan.optional_positions, dtype=torch.int64, device="cpu")
            if len(optional):
                local = optional - prefix
                scores[optional] = (
                    k[local].float() - key[optional].float()
                ).square().sum(dim=(1, 2))
            selected = select_positions(plan, scores)
        # Early layers, INCLUDING the check layer, write all current rows.
        # Later layers' positions have already been reduced to S.
        key[pos], value[pos] = k, v
        write_trace.append(positions)
        if check:
            rows = torch.tensor(
                [p - prefix for p in selected], dtype=torch.int64, device="cpu"
            )
            q, hidden = q[rows], hidden[rows]
            positions = selected
            pos = torch.tensor(positions, dtype=torch.int64, device="cpu")
        query_trace.append(positions)
        attention = causal_attention(q, key, value, pos).reshape(len(pos), model.hidden_size)
        residual = hidden + attention @ weights.output
        normal = _norm(residual, model.rms_epsilon)
        hidden = residual + (F.silu(normal @ weights.gate) * (normal @ weights.up)) @ weights.down
        kvs.append(LayerKV(key, value))
    last_row = positions.index(len(ids) - 1)
    logits = _norm(hidden[last_row], model.rms_epsilon) @ model.lm_head
    return ReferenceResult(
        tuple(kvs), logits, selected, tuple(query_trace), tuple(write_trace),
        RequestCachePolicy.REQUEST_ONLY if fused else RequestCachePolicy.EXACT, plan,
    )


@torch.inference_mode()
def full_prefill(
    model: ReferenceModel, token_ids: torch.Tensor | Sequence[int]
) -> ReferenceResult:
    """Run a fresh accurate CPU Prompt; return layer KV and last-token logits."""
    return _execute(model, _tokens(model, token_ids), None, None)


@torch.inference_mode()
def selective_prefill(
    model: ReferenceModel,
    token_ids: torch.Tensor | Sequence[int],
    cached_kv: Sequence[LayerKV] | None,
    hit_ranges: Sequence[tuple[int, int]],
    config: RecomputeConfig = RecomputeConfig(),
    exact_prefix_length: int = 0,
) -> ReferenceResult:
    """Execute an isolated P0 plan or a complete accurate fallback.

    Material is borrowed read-only, already normalized/rotated to target
    positions. A declared exact prefix must actually be exact; its identity is
    a future directory contract, not inferred here from matching tensor shapes.
    Missing material triggers accurate fallback. Malformed present material
    raises ValueError before writing anything. No serving Context is accessed,
    including on exceptions, and no online execution path calls this function.
    """
    ids = _tokens(model, token_ids)
    plan = build_plan(len(ids), hit_ranges, config, model.num_layers, exact_prefix_length)
    if plan.enabled and cached_kv is None:
        plan = replace(plan, enabled=False, fallback_reason="missing_cached_kv")
    if plan.enabled:
        _validate_material(model, cached_kv, len(ids))
    return _execute(model, ids, cached_kv if plan.enabled else None, plan)
