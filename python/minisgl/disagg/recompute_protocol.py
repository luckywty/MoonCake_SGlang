"""Explicit, bounded user policy; actual cache exactness is decided by P."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

RECOMPUTE_PREFILL_OP = "prefill_to_shared_pool_recompute_v1"


@dataclass(frozen=True)
class RecomputeRequestPolicy:
    ratio: float = 0.15
    check_layer: int = 1
    min_hit_tokens: int = 256
    policy_version: int = 1

    def __post_init__(self):
        if (type(self.ratio) not in (int, float) or not math.isfinite(self.ratio)
                or not 0 < self.ratio <= 1):
            raise ValueError("recompute ratio must be finite and in (0, 1]")
        if type(self.check_layer) is not int or not 1 <= self.check_layer < 256:
            raise ValueError("recompute check_layer must be an integer in [1, 255]")
        if (type(self.min_hit_tokens) is not int or not 256 <= self.min_hit_tokens <= 8192
                or self.min_hit_tokens % 16):
            raise ValueError("recompute minimum hit must be page-aligned and in [256, 8192]")
        if type(self.policy_version) is not int or self.policy_version != 1:
            raise ValueError("unsupported recompute request policy version")

    def to_object(self):
        return asdict(self)

    @classmethod
    def from_object(cls, value):
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError("invalid recompute request policy fields")
        return cls(**value)


def recompute_policy(value):
    """Normalize explicit input without changing the default accurate request."""
    if value is None or isinstance(value, RecomputeRequestPolicy):
        return value
    return RecomputeRequestPolicy.from_object(value)
