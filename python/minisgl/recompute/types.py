"""Request-local data for the CPU reference; no shared-pool ownership changes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch


class RequestCachePolicy(str, Enum):
    """Exact fallback results and request-only fused results stay distinct."""

    EXACT = "EXACT"
    REQUEST_ONLY = "REQUEST_ONLY"


@dataclass(frozen=True)
class LayerKV:
    """One layer's target-position KV, shaped [tokens, kv_heads, head_dim].

    Inputs are borrowed read-only. The executor clones them before any write;
    dataclass immutability alone does not make Torch tensors immutable.
    Keys already include Q/K normalization and target-position RoPE. Source
    lookup, source-position relocation and DMA are outside this CPU contract.
    """

    key: torch.Tensor
    value: torch.Tensor


@dataclass(frozen=True)
class RecomputePlan:
    """CPU position sets; only positions beyond the exact prefix are optional.

    A disabled plan carries a fallback reason. Selection never modifies the
    plan, the material tensors, a serving Req, or the serving global Context.
    """

    enabled: bool
    fallback_reason: str | None
    prompt_length: int
    exact_prefix_length: int
    reused_positions: tuple[int, ...]
    mandatory_positions: tuple[int, ...]
    optional_positions: tuple[int, ...]
    check_layer: int
    ratio: float


@dataclass(frozen=True)
class ReferenceResult:
    """Private results and write/query traces of one completed CPU prefill.

    ``logits`` is the last Prompt token's vocabulary vector. Per-layer traces
    use original positions, including the full KV writes at the check layer.
    Fallbacks execute a fresh full Prompt, without trusting a cached prefix.
    """

    kv: tuple[LayerKV, ...]
    logits: torch.Tensor
    selected_positions: tuple[int, ...]
    query_positions_by_layer: tuple[tuple[int, ...], ...]
    kv_write_positions_by_layer: tuple[tuple[int, ...], ...]
    cache_policy: RequestCachePolicy
    plan: RecomputePlan | None
