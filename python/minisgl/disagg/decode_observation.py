"""Bounded, process-local observations of rows in actual Decode forwards.

Durations cover prepare/forward/sample completion on the service clock. They
are not CUDA kernel timings. The non-forward interval also includes transfers
and control work, so it must not be labelled physical GPU idle time.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque


class DecodeObservation:
    def __init__(self, *, clock=time.monotonic, max_events=64):
        if type(max_events) is not int or max_events < 1:
            raise ValueError("decode history bound must be positive")
        self.clock = clock
        self.lock = threading.Lock()
        self.events = deque(maxlen=max_events)
        self.reset()

    def reset(self):
        """Begin a new observation window without changing requests or caches."""
        with self.lock:
            self.origin = self.clock()
            self.batch_count = self.max_rows = 0
            self.forward_wall = self.row_forward_wall = 0.0
            self.events.clear()

    def record(self, started, finished, request_ids, cache_policies):
        request_ids, cache_policies = tuple(request_ids), tuple(cache_policies)
        if (not request_ids or len(request_ids) != len(cache_policies)
                or not math.isfinite(started) or not math.isfinite(finished) or finished < started):
            raise ValueError("invalid actual Decode batch observation")
        with self.lock:
            if finished <= self.origin:
                return
            started = max(started, self.origin)
            duration, rows = finished - started, len(request_ids)
            self.batch_count += 1
            self.max_rows = max(self.max_rows, rows)
            self.forward_wall += duration
            self.row_forward_wall += rows * duration
            self.events.append({"sequence": self.batch_count, "rows": rows,
                "start_ms": (started - self.origin) * 1000, "duration_ms": duration * 1000,
                "request_ids": list(request_ids), "cache_policies": list(cache_policies)})

    def snapshot(self):
        with self.lock:
            window = max(0.0, self.clock() - self.origin)
            return {"version": 1, "window_wall_ms": window * 1000,
                "batch_count": self.batch_count, "max_batch_rows": self.max_rows,
                "forward_wall_ms": self.forward_wall * 1000,
                "row_forward_wall_ms": self.row_forward_wall * 1000,
                "mean_rows_during_forward": (self.row_forward_wall / self.forward_wall
                                             if self.forward_wall else 0.0),
                "time_weighted_rows": self.row_forward_wall / window if window else 0.0,
                "non_decode_forward_fraction": max(0.0, 1 - self.forward_wall / window) if window else 0.0,
                "recent_batches": [dict(event) for event in self.events]}
