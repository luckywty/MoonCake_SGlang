"""Bounded all-layer page batches; publication/release follows CUDA events."""

from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

from .shared_dram_pool import QUARANTINED, READY, STAGED
from .transfer import TransferBackendUnavailable


@dataclass
class PoolCopyTask:
    controller: object
    row: int
    items: tuple  # (SharedPage, logical token start, number of valid tokens)
    write: bool = False
    launched: int = 0
    completed: int = 0
    pending: list = field(default_factory=list)
    error: Exception | None = None

    @property
    def done(self):
        return self.completed == len(self.items) and not self.pending

    def cancel(self):
        self.completed += len(self.items) - self.launched
        self.launched = len(self.items)

    @torch.inference_mode()
    def progress(self):
        c = self.controller
        kind = "write" if self.write else "read"
        for slot, count in list(self.pending):
            try:
                ready = c.events[kind][slot].query()
            except Exception as exc:
                raise TransferBackendUnavailable(
                    "shared handoff CUDA completion is unknown"
                ) from exc
            if ready:
                self.completed += count
                c.free[kind].append(slot)
                self.pending.remove((slot, count))
        if self.error is not None:
            self.cancel()
        if self.launched == len(self.items) or not c.free[kind]:
            return
        slot = c.free[kind].pop()
        items = self.items[self.launched : self.launched + c.config.batch_pages]
        stream = c.offload_stream if self.write else c.restore_stream
        stage = c.buffers[kind][slot, : len(items)]
        indices = c.indices[kind][slot, : len(items)]
        self.pending.append((slot, len(items)))  # Fence partial failures too.
        try:
            if c.cuda:
                stream.wait_stream(c.s.engine.stream)
            with torch.cuda.stream(stream) if c.cuda else nullcontext():
                full = sum(valid == c.page for _, _, valid in items)
                for i, (page, start, valid) in enumerate(items):
                    indices[i, :valid].copy_(c.s.engine.page_table[self.row, start : start + valid])
                    # PoolCopyTask is used only under a directory grant/claim.
                    generation, state = c.pool.shared.header(page.numa_id, page.slot_id)
                    allowed = (STAGED, QUARANTINED) if self.write else (READY,)
                    if generation != page.generation or state not in allowed:
                        raise ValueError("shared handoff generation/state changed before DMA")
                if self.write and full:
                    c.s.engine.kv_cache.export_pages_into(stage[:full], indices[:full])
                for i, (page, _, valid) in enumerate(items):
                    size = valid * c.s.layout.bytes_per_token
                    host = c.pool.shared.tensor(page.numa_id, page.slot_id, c.page_bytes)[:size]
                    if self.write:
                        if valid != c.page:
                            c.s.engine.kv_cache.export_page_into(
                                stage[i, :size], indices[i, :valid]
                            )
                        host.copy_(stage[i, :size], non_blocking=c.cuda)
                    else:
                        stage[i, :size].copy_(host, non_blocking=c.cuda)
                if not self.write:
                    if full:
                        c.s.engine.kv_cache.import_pages_from(stage[:full], indices[:full])
                    for i, (_, _, valid) in enumerate(items):
                        if valid != c.page:
                            size = valid * c.s.layout.bytes_per_token
                            c.s.engine.kv_cache.import_page_from(
                                stage[i, :size], indices[i, :valid]
                            )
        except Exception as exc:
            self.error = exc
        finally:
            self.launched += len(items)
            c._record(c.events[kind][slot], stream)
