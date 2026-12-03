"""Opt-in batch diagnostics; stream spans are not pure CUDA kernel time.

No torch import, CUDA query, synchronization or event allocation occurs while
disabled. Collection is allowed only after the caller's existing tail fence.
CPU spans measure host submission and any host waits inside each stage. GPU
event spans follow the current execution stream and may include queue gaps.
"""

from __future__ import annotations

import math
import re
import time


class StageProfiler:
    def __init__(self, enabled=False, *, event_factory=None, clock=time.perf_counter):
        if type(enabled) is not bool:
            raise ValueError("profile enabled must be boolean")
        self.enabled, self.event_factory, self.clock = enabled, event_factory, clock
        self.stages = {}

    def _event(self):
        if self.event_factory is None:
            import torch

            return torch.cuda.Event(enable_timing=True)
        return self.event_factory()

    def start(self, name):
        if not self.enabled:
            return
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name)
                or name in self.stages or len(self.stages) >= 12):
            raise ValueError("invalid, repeated or excessive profile stage")
        event = self._event()
        event.record()
        self.stages[name] = [event, None, self.clock(), None]

    def stop(self, name):
        if not self.enabled:
            return
        state = self.stages[name]
        if state[1] is not None:
            raise ValueError("profile stage already ended")
        event = self._event()
        event.record()
        state[1], state[3] = event, self.clock()

    def collect(self, completion_event):
        if not self.enabled:
            return {}
        if not completion_event.query():
            raise RuntimeError("profile collection requires the existing completed batch fence")
        output = {}
        for name, (start, end, host_start, host_end) in self.stages.items():
            if end is None:
                raise RuntimeError("profile stage did not complete")
            values = (start.elapsed_time(end), (host_end - host_start) * 1000)
            if any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError("profile spans must be finite and nonnegative")
            output[f"gpu_{name}_ms"], output[f"cpu_{name}_ms"] = values
        return output
