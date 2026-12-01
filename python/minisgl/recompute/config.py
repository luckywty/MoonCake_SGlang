"""Configuration for the isolated P0 reference, not serving CLI arguments."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RecomputeConfig:
    """Control planning of an offline whole-prompt recompute.

    ``enabled`` defaults to false. P0 validates token coverage and CPU math;
    it does not estimate GPU workspace or authorize any production execution.
    Smaller full-page fixtures may lower ``min_hit_tokens`` without implementing
    the future 256-token source catalog.
    """

    enabled: bool = False
    check_layer: int = 1
    ratio: float = 0.15
    page_size: int = 16
    fragment_tokens: int = 256
    min_hit_tokens: int = 256
    max_prompt_tokens: int = 8192

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if type(self.check_layer) is not int or self.check_layer < 1:
            raise ValueError("check_layer must be an integer >= 1")
        if (
            type(self.ratio) not in (int, float)
            or not math.isfinite(self.ratio)
            or not 0 < self.ratio <= 1
        ):
            raise ValueError("ratio must be finite and in (0, 1]")
        if type(self.page_size) is not int or self.page_size != 16:
            raise ValueError("the initial contract requires page_size=16")
        for name in ("fragment_tokens", "min_hit_tokens", "max_prompt_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.fragment_tokens % self.page_size:
            raise ValueError("fragment_tokens must be a multiple of page_size")
