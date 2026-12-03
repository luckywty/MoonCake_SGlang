"""Submit a whole handoff asynchronously, reusing bounded all-layer staging.

Only the service thread takes/returns a staging slot. A dedicated submitter
queues every batch on one CUDA stream; batches reuse that slot in stream order.
The service polls ONE completion event, never one event per Decode step/batch.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Event

import torch

from .shared_dram_pool import QUARANTINED, READY, STAGED
from .transfer import TransferBackendUnavailable


def copy_payload_accounting(items, bytes_per_token, local_numa_id):
    """Payload geometry, read only after the task's existing completion fence.

    This counts host/device KV payload, excluding directory headers and the
    additional GPU staging gather/scatter. NUMA locality is relative to the
    worker's actual GPU memory node, independently of its CPU binding.
    """
    total = sum(valid for _, _, valid in items) * bytes_per_token
    local = sum(valid for page, _, valid in items if page.numa_id == local_numa_id) * bytes_per_token
    return {"payload_bytes": total, "local_payload_bytes": local,
            "remote_payload_bytes": total - local}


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
    future: object = None
    cancelled: Event = field(default_factory=Event)
    producer: object = field(init=False, default=None)

    def __post_init__(self):
        if self.controller.cuda and self.items:
            # Capture at creation, including when staging is currently full.
            # Capturing at eventual submission could include the next Prefill.
            self.producer = torch.cuda.Event()
            self.producer.record(self.controller.s.engine.stream)

    @property
    def done(self):
        return self.completed == len(self.items) and not self.pending

    def cancel(self):
        self.cancelled.set()
        if not self.pending:
            self.launched = self.completed = len(self.items)

    @torch.inference_mode()
    def _submit(self, slot, producer):
        c = self.controller
        kind = "write" if self.write else "read"
        stream = c.offload_stream if self.write else c.restore_stream
        error = None
        try:
            with torch.cuda.device(c.s.device) if c.cuda else nullcontext():
                with torch.cuda.stream(stream) if c.cuda else nullcontext():
                    try:
                        if producer is not None:
                            # Snapshot fence: never wait for a later, unrelated Prefill.
                            stream.wait_event(producer)
                        self._enqueue(c, slot, stream)
                    except Exception as exc:
                        error = exc
                    finally:
                        # Also fence partially submitted failures and cancellation.
                        c._record(c.events[kind][slot], stream)
        except Exception as exc:
            raise TransferBackendUnavailable(
                "cannot fence asynchronous shared-pool copy submission"
            ) from exc
        return error

    def _enqueue(self, c, slot, stream):
        # Physical order coalesces adjacent SHM slots. Logical GPU destinations
        # still come from each item's token offset; descriptor order is unchanged.
        items = sorted(self.items, key=lambda v: (v[2] != c.page, v[0].numa_id, v[0].slot_id))
        if self.cancelled.is_set():
            return
        positions = torch.tensor(
            [start + j for _, start, valid in items for j in range(valid)],
            dtype=torch.int64,
            pin_memory=c.cuda,
        )
        positions = positions.to(c.s.device, non_blocking=c.cuda)
        indices = c.s.engine.page_table[self.row].index_select(0, positions).to(torch.int64)
        cursor = 0
        kind = "write" if self.write else "read"
        for offset in range(0, len(items), c.config.batch_pages):
            if self.cancelled.is_set():
                break
            batch = items[offset : offset + c.config.batch_pages]
            stage = c.buffers[kind][slot, : len(batch)]
            full = sum(valid == c.page for _, _, valid in batch)
            valid_count = sum(valid for _, _, valid in batch)
            batch_indices = indices[cursor : cursor + valid_count]
            cursor += valid_count
            full_indices = batch_indices[: full * c.page].view(full, c.page)
            for page, _, _ in batch:
                generation, state = c.pool.shared.header(page.numa_id, page.slot_id)
                allowed = (STAGED, QUARANTINED) if self.write else (READY,)
                if generation != page.generation or state not in allowed:
                    raise ValueError("shared handoff generation/state changed before DMA")
            if self.write and full:
                c.s.engine.kv_cache.export_pages_into(stage[:full], full_indices)
            # A strided 2D DMA skips directory headers between adjacent payloads.
            first = 0
            while first < full:
                page = batch[first][0]
                end = first + 1
                while (
                    end < full
                    and batch[end][0].numa_id == page.numa_id
                    and batch[end][0].slot_id == page.slot_id + end - first
                ):
                    end += 1
                c.pool.shared.copy_pages(
                    page.numa_id, page.slot_id, stage[first:end], write=self.write, stream=stream
                )
                first = end
            for i in range(full, len(batch)):
                page, _, valid = batch[i]
                size = valid * c.s.layout.bytes_per_token
                tail_indices = batch_indices[full * c.page :]
                host = c.pool.shared.tensor(page.numa_id, page.slot_id, c.page_bytes)[:size]
                if self.write:
                    c.s.engine.kv_cache.export_page_into(stage[i, :size], tail_indices)
                    host.copy_(stage[i, :size], non_blocking=c.cuda)
                else:
                    stage[i, :size].copy_(host, non_blocking=c.cuda)
                    c.s.engine.kv_cache.import_page_from(stage[i, :size], tail_indices)
            if not self.write and full:
                c.s.engine.kv_cache.import_pages_from(stage[:full], full_indices)

    @torch.inference_mode()
    def progress(self):
        c = self.controller
        kind = "write" if self.write else "read"
        if self.pending:
            if not self.future.done():
                return  # Submission itself never occupies the service thread.
            self.error = self.future.result()
            slot, count = self.pending[0]
            try:
                ready = c.events[kind][slot].query()
            except Exception as exc:
                raise TransferBackendUnavailable(
                    "shared handoff CUDA completion is unknown"
                ) from exc
            if ready:
                self.completed += count
                c.free[kind].append(slot)
                self.pending.clear()
            return
        if self.done or not c.free[kind]:
            return
        if self.cancelled.is_set():
            self.cancel()
            return
        if getattr(c, "handoff_executor", None) is None:
            c.handoff_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pd-pool-copy"
            )
        slot = c.free[kind].pop()
        self.pending.append((slot, len(self.items)))
        try:
            self.future = c.handoff_executor.submit(self._submit, slot, self.producer)
        except BaseException:
            self.pending.clear()
            c.free[kind].append(slot)
            raise  # No DMA was submitted, so cleanup needs no completion fence.
        self.launched = len(self.items)
