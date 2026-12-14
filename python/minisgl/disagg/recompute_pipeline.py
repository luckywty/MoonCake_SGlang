"""Restore and relocate one future layer while the current layer computes."""

from __future__ import annotations

import time
from contextlib import nullcontext

import torch

from minisgl.recompute.runtime import rerotate_keys

from .shared_dram_pool import READY
from .transfer import TransferBackendUnavailable


class LayeredKVRestore:
    """One batch borrows one existing read staging slot until its DMA fence.

    Layer events cover H2D, scatter and K relocation. The compute stream waits
    only for its current layer. The next layer uses the same staging storage
    in transfer-stream order and writes separate private KV storage. Source
    grants remain owned until the final submitted transfer has completed.
    """

    def __init__(self, controller, contexts, *, profile=False):
        self.c, self.contexts = controller, tuple(contexts)
        self.check_layer = self.contexts[0].recompute_plan.check_layer
        self.layers = controller.s.layout.layers
        self.layer_bytes = controller.page_bytes // self.layers
        self.profile = profile
        self.ready = {}
        self.copy_spans, self.relocation_spans, self.compute_spans = [], [], []
        self.restores = []
        self.error = None
        self._sealed = self._done = False
        self.started = None
        self.elapsed_ms = None
        self.completion = torch.cuda.Event() if controller.cuda else None
        self.slot = controller.free["read"].pop()

    def _stream(self):
        return torch.cuda.stream(self.c.restore_stream) if self.c.cuda else nullcontext()

    def _event(self, stream, *, timing=False):
        if not self.c.cuda:
            return None
        event = torch.cuda.Event(enable_timing=timing)
        event.record(stream)
        return event

    def _indices(self, values):
        return torch.tensor(values, dtype=torch.int64, pin_memory=self.c.cuda).to(
            self.c.s.device, non_blocking=self.c.cuda)

    def _prepare(self):
        c = self.c
        self.started = time.monotonic()
        producer = self._event(c.s.engine.stream)
        with self._stream():
            if producer is not None:
                c.restore_stream.wait_event(producer)
            for ctx in self.contexts:
                items = sorted(ctx.fragment_items, key=lambda v: (v[0].numa_id, v[0].slot_id))
                for page, _, valid in items:
                    if valid != c.page or c.pool.shared.header(page.numa_id, page.slot_id) != (
                            page.generation, READY):
                        raise ValueError("fragment generation/state changed before layered DMA")
                positions = self._indices([start + j for _, start, _ in items for j in range(c.page)])
                row = c.s.engine.page_table[ctx.req.table_idx]
                indices = row.index_select(0, positions).long().view(-1, c.page)
                displaced = [m for m in ctx.fragment_matches if m.source_start != m.target_start]
                old = self._indices([m.source_start + j for m in displaced for j in range(m.length)])
                new = self._indices([m.target_start + j for m in displaced for j in range(m.length)])
                slots = row.index_select(0, new).long()
                self.restores.append((items, indices, old, new, slots))

    def _enqueue(self, layer_id):
        c = self.c
        with self._stream():
            begin = self._event(c.restore_stream, timing=True) if self.profile else None
            # The existing slot holds all layers of several pages. During a
            # single-layer transfer its full capacity batches many more pages.
            stage = c.buffers["read"][self.slot].view(-1, self.layer_bytes)
            capacity = len(stage)
            for items, indices, _, _, _ in self.restores:
                for offset in range(0, len(items), capacity):
                    batch = items[offset:offset + capacity]
                    first = 0
                    while first < len(batch):
                        page = batch[first][0]
                        end = first + 1
                        while (end < len(batch) and batch[end][0].numa_id == page.numa_id
                               and batch[end][0].slot_id == page.slot_id + end - first):
                            end += 1
                        c.pool.shared.copy_pages(
                            page.numa_id, page.slot_id, stage[first:end], write=False,
                            stream=c.restore_stream, byte_offset=layer_id * self.layer_bytes)
                        first = end
                    c.s.engine.kv_cache.import_layer_pages_from(
                        stage[:len(batch)], indices[offset:offset + len(batch)], layer_id)
            copied = self._event(c.restore_stream, timing=True) if self.profile else None
            for _, _, old, new, slots in self.restores:
                if not len(slots):
                    continue
                keys = c.s.engine.kv_cache.k_cache(layer_id).flatten(0, 1)
                cache = c.s.engine.model.model.layers.op_list[layer_id].self_attn.attn.rotary._cos_sin_cache
                rotated = rerotate_keys(keys.index_select(0, slots), old, new, cache,
                                       check_positions=False)
                keys.index_copy_(0, slots, rotated)
            self.ready[layer_id] = self._event(c.restore_stream, timing=self.profile)
            if self.profile:
                self.copy_spans.append((begin, copied))
                self.relocation_spans.append((copied, self.ready[layer_id]))
        if layer_id == self.layers - 1:
            self.seal()

    def before_layer(self, layer_id):
        if self.started is None:
            self._prepare()
            self._enqueue(self.check_layer)
        if layer_id >= self.check_layer:
            if self.c.cuda:
                self.c.s.engine.stream.wait_event(self.ready[layer_id])
            if layer_id + 1 < self.layers:
                self._enqueue(layer_id + 1)
        if self.profile:
            self.compute_spans.append([self._event(self.c.s.engine.stream, timing=True), None])

    def after_layer(self, layer_id):
        if self.profile:
            self.compute_spans[-1][1] = self._event(self.c.s.engine.stream, timing=True)

    def seal(self):
        """Fence all submitted reads, including a partially failed traversal."""
        if not self._sealed:
            with self._stream():
                if self.c.cuda:
                    self.c._record(self.completion, self.c.restore_stream)
            self._sealed = True

    def cancel(self):
        # A batch's surviving requests still use its shared transfer fence.
        # The service calls this after host submission has finished.
        self.seal()

    def progress(self):
        if self._done or not self._sealed:
            return
        try:
            ready = not self.c.cuda or self.completion.query()
        except Exception as exc:
            raise TransferBackendUnavailable("layered KV completion is unknown") from exc
        if ready:
            self.c.free["read"].append(self.slot)
            self.elapsed_ms = 1000 * (time.monotonic() - self.started) if self.started else 0.0
            self._done = True

    @property
    def done(self):
        return self._done

    def query(self):
        self.progress()
        return self.done

    def collect_profile(self):
        if not self.done:
            raise RuntimeError("layered KV diagnostics require the transfer completion fence")
        metrics = {"kv_pipeline_enabled": 1, "kv_loaded_layers": len(self.ready), "kv_prefetch_depth": 1}
        timings = {"pipeline_restore_span_ms": self.elapsed_ms}
        if self.profile and self.c.cuda:
            origin = self.copy_spans[0][0]
            transfers = self.copy_spans + self.relocation_spans
            copies = [(origin.elapsed_time(a), origin.elapsed_time(b)) for a, b in transfers]
            computes = [(origin.elapsed_time(a), origin.elapsed_time(b)) for a, b in self.compute_spans]
            timings.update(
                gpu_pipeline_load_ms=sum(a.elapsed_time(b) for a, b in self.copy_spans),
                gpu_pipeline_relocation_ms=sum(a.elapsed_time(b) for a, b in self.relocation_spans),
                gpu_pipeline_overlap_ms=sum(max(0.0, min(b, d) - max(a, c))
                                            for a, b in copies for c, d in computes))
        return {"metrics": metrics, "timings": timings}
