"""CPU payload/fence regressions for whole-request shared-pool submissions."""

import ctypes
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace as NS

import minisgl.distributed.info as tp_info
import pytest
import torch
from minisgl.disagg import shared_dram_pool as pool_module
from minisgl.disagg.dram_controller import DramController
from minisgl.disagg.dram_protocol import DramConfig
from minisgl.disagg.pool_handoff_copy import PoolCopyTask
from minisgl.disagg.protocol import KVLayout
from minisgl.disagg.shared_dram_pool import (
    READY,
    STAGED,
    SharedDramManifest,
    SharedDramPool,
    SharedPage,
)
from minisgl.disagg.transfer import TransferBackendUnavailable
from minisgl.kvcache.mha_pool import MHAKVCache


def memory_pool(page_bytes, slots):
    """Real slot headers/layout over bytearrays, without sockets/NUMA/CUDA."""
    pool = SharedDramPool.__new__(SharedDramPool)
    pool.manifest = SharedDramManifest(
        "cpu-copy",
        "test-host",
        page_bytes,
        16,
        "test",
        {0: slots, 1: slots},
        {"p": 0, "d": 1},
        "/tmp/unused-copy-directory",
        "a" * 32,
    )
    pool.regions = {
        node: bytearray(pool.manifest.segment_bytes(node)) for node in pool.manifest.node_slots
    }
    pool._registered = []
    return pool


@pytest.fixture
def copies(monkeypatch):
    monkeypatch.setattr(tp_info, "_TP_INFO", tp_info.DistributedInfo(0, 1))
    controllers = []

    def make(tokens, *, fragmented=False, dtype=torch.float32, batch_pages=8):
        page = 16
        count = (tokens + page - 1) // page
        layout = KVLayout("a" * 64, str(dtype).removeprefix("torch."), 3, 2, 4, page)
        kv = MHAKVCache(2, 3, 4, count + 2, page, dtype, torch.device("cpu"))
        kv._kv_buffer.copy_(
            torch.arange(kv._kv_buffer.numel()).remainder(127).reshape(kv._kv_buffer.shape)
        )
        mapping = torch.randperm((count + 2) * page, generator=torch.Generator().manual_seed(42))
        scheduler = NS(
            device=torch.device("cpu"),
            layout=layout,
            table_manager=NS(_max_running_reqs=4),
            engine=NS(kv_cache=kv, page_table=mapping.to(torch.int32).view(1, -1)),
        )
        pool = memory_pool(layout.bytes_per_token * page, count * 2 + 4)
        slots = random.Random(17).sample(range(count * 2), count) if fragmented else range(count)
        items = []
        for i, slot in enumerate(slots):
            node = i % 2 if fragmented else 0
            shared = SharedPage(f"{i + 1:064x}", node, slot, i + 1)
            pool.set_header(node, slot, shared.generation, STAGED)
            items.append((shared, i * page, min(page, tokens - i * page)))
        controller = DramController(
            scheduler, NS(shared=pool), None, DramConfig(capacity_bytes=1, batch_pages=batch_pages)
        )
        controllers.append(controller)
        return controller, tuple(items)

    yield make
    for controller in controllers:
        controller.close()


def finish_in_two_calls(task):
    task.progress()
    assert task.launched == len(task.items) and len(task.pending) == 1
    assert task.future.result(timeout=5) is None  # Test-only wait; service never waits here.
    task.progress()
    assert task.done and task.error is None


@pytest.mark.parametrize("tokens", [4096, 8192, 8199])
@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch_pages", [8, 64])
def test_whole_request_two_progress_calls_preserve_layout_and_tail(
    copies, tokens, fragmented, dtype, batch_pages
):
    c, items = copies(tokens, fragmented=fragmented, dtype=dtype, batch_pages=batch_pages)
    original = c.s.engine.kv_cache._kv_buffer.clone()
    headers = {
        n: [c.pool.shared.header(n, s) for s in range(c.pool.shared.manifest.node_slots[n])]
        for n in c.pool.shared.regions
    }
    finish_in_two_calls(PoolCopyTask(c, 0, items, write=True))
    for page, start, valid in items:
        indices = c.s.engine.page_table[0, start : start + valid].to(torch.int64)
        expected = torch.stack(
            [
                original[:, layer].flatten(1, 2).index_select(1, indices)
                for layer in range(original.shape[1])
            ]
        )
        payload = c.pool.shared.tensor(page.numa_id, page.slot_id, c.page_bytes)
        size = valid * c.s.layout.bytes_per_token
        assert torch.equal(payload[:size], expected.contiguous().view(torch.uint8).flatten())
        assert not payload[size:].any()  # Invalid tail tokens must never be written.
    for node, values in headers.items():
        assert [c.pool.shared.header(node, s) for s in range(len(values))] == values
    for page, _, _ in items:
        c.pool.shared.set_header(page.numa_id, page.slot_id, page.generation, READY)
    c.s.engine.kv_cache._kv_buffer.zero_()
    finish_in_two_calls(PoolCopyTask(c, 0, items))
    active = c.s.engine.page_table[0, :tokens].to(torch.int64)
    mask = torch.zeros(original.shape[2] * c.page, dtype=torch.bool).index_fill_(0, active, True)
    expected = original.flatten(2, 3).clone()
    expected[:, :, ~mask] = 0
    assert torch.equal(c.s.engine.kv_cache._kv_buffer.flatten(2, 3), expected)


def test_submission_does_not_block_service_and_cancel_retains_slot_until_fence(copies, monkeypatch):
    c, items = copies(8192)
    entered, release, fence = threading.Event(), threading.Event(), threading.Event()
    original = c.pool.shared.copy_pages

    def held_copy(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return original(*args, **kwargs)

    monkeypatch.setattr(c.pool.shared, "copy_pages", held_copy)
    c.events["write"] = [NS(query=fence.is_set), NS(query=fence.is_set)]
    task = PoolCopyTask(c, 0, items, write=True)
    try:
        task.progress()
        assert entered.wait(2)
        task.progress()  # The submitter is held; progress must still return.
        assert not task.done and len(c.free["write"]) == 1
        task.cancel()
        release.set()
        task.future.result(timeout=3)
        task.progress()
        assert not task.done and len(c.free["write"]) == 1
        fence.set()
        task.progress()
        assert task.done and len(c.free["write"]) == 2
    finally:
        release.set()
        fence.set()
        task.future.result(timeout=3)
        task.progress()


def test_partial_submission_error_is_fenced_before_staging_reuse(copies, monkeypatch):
    c, items = copies(4096)
    fence = threading.Event()
    original = c.pool.shared.copy_pages
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("injected enqueue error after first DMA")
        return original(*args, **kwargs)

    monkeypatch.setattr(c.pool.shared, "copy_pages", fail_second)
    c.events["write"] = [NS(query=fence.is_set), NS(query=fence.is_set)]
    task = PoolCopyTask(c, 0, items, write=True)
    task.progress()
    assert isinstance(task.future.result(timeout=3), RuntimeError)
    task.progress()
    assert not task.done and len(c.free["write"]) == 1
    fence.set()
    task.progress()
    assert task.done and isinstance(task.error, RuntimeError)


def test_unknown_completion_never_returns_staging(copies, monkeypatch):
    c, items = copies(16)
    task = PoolCopyTask(c, 0, items, write=True)
    task.progress()
    task.future.result(timeout=3)

    def broken():
        raise RuntimeError("unknown CUDA completion")

    slot = task.pending[0][0]
    monkeypatch.setattr(c.events["write"][slot], "query", broken)
    with pytest.raises(TransferBackendUnavailable, match="completion is unknown"):
        task.progress()
    assert len(c.free["write"]) == 1


@pytest.mark.parametrize("count", [1, 8, 64])
@pytest.mark.parametrize("byte_offset", [None, 16])
def test_cuda_2d_dma_arguments_skip_headers_in_both_directions(monkeypatch, count, byte_offset):
    pool = memory_pool(64, count + 3)
    pool._registered = [1]
    width = 64 if byte_offset is None else 16
    stage = torch.arange(count * width).remainder(251).to(torch.uint8).view(count, width)
    headers = [pool.header(0, s) for s in range(count + 3)]
    calls = []

    def copy(dst, dpitch, src, spitch, width, height, kind, stream):
        calls.append((dpitch, spitch, width, height, kind, stream))
        for row in range(height):
            ctypes.memmove(dst + row * dpitch, src + row * spitch, width)

    monkeypatch.setattr(pool_module, "_cuda_memcpy2d", copy)
    fake_gpu = NS(
        dtype=stage.dtype,
        ndim=2,
        shape=stage.shape,
        is_contiguous=lambda: True,
        device=NS(type="cuda"),
        data_ptr=stage.data_ptr,
    )
    pool.copy_pages(0, 1, fake_gpu, write=True, stream=NS(cuda_stream=123), byte_offset=byte_offset)
    expected = stage.clone()
    stage.zero_()
    pool.copy_pages(0, 1, fake_gpu, write=False, stream=NS(cuda_stream=123), byte_offset=byte_offset)
    assert torch.equal(stage, expected)
    assert [pool.header(0, s) for s in range(count + 3)] == headers
    pitch = pool.manifest.stride
    assert calls == [(pitch, width, width, count, 2, 123), (width, pitch, width, count, 1, 123)]


@pytest.mark.parametrize("offset", [-1, True, 60])
def test_layer_region_bounds_rejected_before_payload_mutation(offset):
    pool = memory_pool(64, 4)
    before = bytes(pool.regions[0])
    with pytest.raises(ValueError, match="payload region"):
        pool.copy_pages(0, 1, torch.ones((2, 16), dtype=torch.uint8), write=True, byte_offset=offset)
    assert bytes(pool.regions[0]) == before


def test_cpu_batch_bounds_are_validated_before_writing():
    pool = memory_pool(64, 4)
    before = bytes(pool.regions[0])
    with pytest.raises(ValueError, match="invalid shared relay slot"):
        pool.copy_pages(0, 3, torch.ones((2, 64), dtype=torch.uint8), write=True)
    assert bytes(pool.regions[0]) == before


def test_copy_waits_for_captured_producer_not_later_prefill(copies, monkeypatch):
    c, items = copies(4096)
    release, entered = threading.Event(), threading.Event()
    c.handoff_executor = ThreadPoolExecutor(max_workers=1)

    def hold_submitter():
        entered.set()
        assert release.wait(3)

    blocker = c.handoff_executor.submit(hold_submitter)
    assert entered.wait(2)
    engine = c.s.engine.stream = NS(generation=1)
    waited = []

    class Producer:
        def record(self, stream):
            self.generation = stream.generation

    copy_stream = c.offload_stream = NS(wait_event=lambda event: waited.append(event.generation))
    c.cuda = True
    monkeypatch.setattr(torch.cuda, "Event", Producer)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(c, "_record", lambda *args: None)
    c.free["write"].clear()
    task = PoolCopyTask(c, 0, items, write=True)
    monkeypatch.setattr(task, "_enqueue", lambda *args: None)
    try:
        task.progress()  # No staging yet, but producer generation 1 is captured.
        assert task.future is None
        engine.generation = 2  # The next long Prefill was submitted meanwhile.
        c.free["write"].append(0)
        task.progress()
        release.set()
        blocker.result(timeout=3)
        task.future.result(timeout=3)
        task.progress()
        assert task.done and waited == [1]
        assert copy_stream is c.offload_stream
    finally:
        release.set()


def test_empty_and_cancelled_unsubmitted_tasks_need_no_executor(copies):
    c, items = copies(8192)
    empty = PoolCopyTask(c, 0, ())
    empty.progress()
    cancelled = PoolCopyTask(c, 0, items)
    cancelled.cancel()
    cancelled.progress()
    assert empty.done and cancelled.done and c.handoff_executor is None


def test_record_failure_never_returns_staging_or_reports_completion(copies, monkeypatch):
    c, items = copies(4096)

    def broken_record(*args):
        raise RuntimeError("cannot record copy completion")

    monkeypatch.setattr(c, "_record", broken_record)
    task = PoolCopyTask(c, 0, items, write=True)
    task.progress()
    with pytest.raises(TransferBackendUnavailable, match="cannot fence"):
        task.future.result(timeout=3)
    with pytest.raises(TransferBackendUnavailable, match="cannot fence"):
        task.progress()
    assert not task.done and len(c.free["write"]) == 1
