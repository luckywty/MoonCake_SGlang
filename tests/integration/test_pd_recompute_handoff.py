"""CPU model, real SHM/RPC and P3 ownership; not a GPU quality/performance test.

The reference model has no RoPE. Its explicit relocation adapter is therefore
a no-op. A deliberate final-KV change detects D Radix replacement and verifies
that the descriptor carries the final request state rather than source KV.
"""

import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import pytest
import torch
from minisgl.disagg.client import RemoteCapacityError, RemoteWorkerError, response
from minisgl.disagg.control import StartRequest
from minisgl.disagg.dram_protocol import DramConfig
from minisgl.disagg.fragment_index import FragmentIndexConfig
from minisgl.disagg.numa import host_id
from minisgl.disagg.pool_handoff_client import stream_shared_pool
from minisgl.disagg.pool_handoff_protocol import SharedPoolHandoffBackend, parse_handoff_descriptor
from minisgl.disagg.recompute_protocol import RECOMPUTE_PREFILL_OP, RecomputeRequestPolicy
from minisgl.disagg.service import WorkerService
from minisgl.disagg.shared_dram_directory import SharedDramDirectory, SharedDramServer
from minisgl.disagg.shared_dram_pool import SharedDramManifest, SharedDramPool
from minisgl.kvcache.mha_pool import MHAKVCache
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import PrefillManager
from minisgl.scheduler.table import TableManager
from pd_cache_reference import cpu_radix_compare  # noqa: F401
from pd_reference import cpu_scheduler
from test_pd_pool_handoff import ServiceChannel
from test_pd_shared_history import until
from test_pd_shm import fake_cuda  # noqa: F401


SOURCE = tuple(range(1, 17)) * 16
TARGET = (21,) * 16 + SOURCE + (22,) * 5


def large_scheduler(role):
    s = cpu_scheduler(role, page_size=16, max_running_req=4, prefill_budget=512, cache_type="radix")
    engine = s.engine
    engine.num_pages, engine.max_seq_len = 128, 512
    engine.page_table = torch.zeros((5, 512), dtype=torch.int32)
    engine.kv_cache = MHAKVCache(1, 2, 8, 129, 16, torch.float32, torch.device("cpu"))
    engine.kv_cache._kv_buffer.zero_()
    s.table_manager = TableManager(4, engine.page_table)
    s.cache_manager = CacheManager(128, 16, engine.page_table, "radix")
    if role == "decode":
        s.cache_manager.free_slots = s.cache_manager.free_slots.flip(0)
    s.decode_manager = DecodeManager(16)
    s.prefill_manager = PrefillManager(s.cache_manager, s.table_manager, s.decode_manager)
    s.token_pool = s.table_manager.token_pool
    return s


def snapshot(s, req, length):
    slots = s.engine.page_table[req.table_idx, :length].long()
    return tuple(tensor.flatten(0, 1).index_select(0, slots).clone()
                 for layer in range(s.layout.layers)
                 for tensor in (s.engine.kv_cache.k_cache(layer), s.engine.kv_cache.v_cache(layer)))


@contextmanager
def recompute_cluster(*, enabled=True):
    p_scheduler, d_scheduler = [large_scheduler(role) for role in ("prefill", "decode")]
    with tempfile.TemporaryDirectory(prefix="msgl-p3-") as root, ExitStack() as cleanup:
        layout = p_scheduler.layout
        manifest = SharedDramManifest(
            name=f"minisgl_p3_test_{uuid4().hex}", host_id=host_id(),
            page_bytes=16 * layout.bytes_per_token, page_size=16, cache_namespace="default",
            node_slots={0: 64, 1: 64}, worker_numa={"p": 0, "d": 1},
            directory_socket=str(Path(root) / "directory.sock"), secret=uuid4().hex,
        ).validate()
        path = Path(root) / "manifest.json"
        path.write_text(manifest.to_json())
        pool = SharedDramPool(manifest, create=True, initialize=False)
        cleanup.callback(pool.close)
        directory = SharedDramDirectory(pool, fragment_config=FragmentIndexConfig(enabled=enabled))
        server = SharedDramServer(directory)
        cleanup.callback(server.close)
        trace = {"forwards": [], "relocations": [], "source_released_in_forward": []}

        def forward(batch, plan):
            # The metadata release must progress without depending on this forward returning.
            until(lambda: directory.health()["fragment_source_reserved_pages"] == 0)
            trace["source_released_in_forward"].append(True)
            output = p_scheduler.engine.forward_batch(batch, None)
            req = batch.reqs[0]
            slots = batch.out_loc.long()
            values = p_scheduler.engine.kv_cache.v_cache(1).flatten(0, 1)
            values.index_add_(0, slots, torch.full((len(slots), 1, 8), 7.0))
            trace["forwards"].append(snapshot(p_scheduler, req, len(batch.input_ids)))
            p_scheduler.token_pool[req.table_idx, req.cached_len] = output.next_tokens_gpu[0]
            return output

        p_scheduler.recompute_forward = forward
        p_scheduler.recompute_relocate = lambda row, matches: trace["relocations"].append((row, matches))
        services = []
        for s in (p_scheduler, d_scheduler):
            s.pd_service_config = {
                "dram": asdict(DramConfig(capacity_bytes=manifest.registered_bytes, batch_pages=4)),
                "dram_cache_mode": "shared_shm", "shared_dram_manifest": str(path),
                "decode_radix_cache": True, "batch_wait_ms": 0, "numa_id": 0,
                "host_id": manifest.host_id, "selective_recompute": enabled,
            }
            service = WorkerService(s, SharedPoolHandoffBackend(), 10)
            services.append(service)
            cleanup.callback(service.close)
        p, d = services
        yield p, d, directory, pool, trace
        for service in services:
            for ctx in service.contexts.values():
                ctx.session.cancelled.set()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
        assert directory.health()["fragment_source_reserved_pages"] == 0
        assert directory.health()["handoff_reserved_pages"] == directory.health()["temporary_pages"] == 0


def run_stream(p, d, prompt, *, policy=None, busy=0):
    request = StartRequest(str(uuid4()), 0, tuple(prompt), 4, True)
    pc = ServiceChannel(p, (p, d))
    descriptors, metrics = [], {}

    def admit(descriptor, remaining):
        descriptors.append(descriptor)
        if len(descriptors) <= busy:
            raise RemoteCapacityError("injected busy")
        dc = ServiceChannel(d, (p, d))
        dc.send({"op": "admit_from_shared_pool", "attempt_id": str(uuid4()),
                 "descriptor": descriptor.to_object()})
        try:
            response(dc, "admitted")
        except BaseException:
            dc.close()
            raise
        return dc

    stream = stream_shared_pool(
        request, pc, p._shared_identity(), admit, timeout=10, queue_timeout=2,
        backoff=0.001, queue_slots=threading.BoundedSemaphore(4), timings=metrics,
        recompute_policy=policy, prefill_capabilities=p.recompute_capabilities,
        decode_capabilities=d.recompute_capabilities,
    )
    return stream, pc, descriptors, metrics


def complete(p, d, prompt, **kwargs):
    stream, pc, descriptors, metrics = run_stream(p, d, prompt, **kwargs)
    try:
        output = list(stream)
        assert len(output) == 4
    finally:
        stream.close()
        pc.close()
    until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
    return descriptors, output, metrics


def test_v2_carries_final_private_kv_without_d_radix_or_history_pollution(cpu_radix_compare, monkeypatch):  # noqa: F811
    with recompute_cluster() as (p, d, directory, pool, trace):
        complete(p, d, SOURCE)
        complete(p, d, TARGET)  # D now holds an accurate canonical prefix for this exact text.
        assert d.s.cache_manager.prefix_cache.peek_prefix_len(torch.tensor(TARGET)) >= 256
        baseline = [s.s.cache_manager.prefix_cache.size_info.total_size for s in (p, d)]
        source_hints = p.dram_pool.client.lookup_fragments(SOURCE)
        source = directory.fragment_catalog.get(source_hints[0].record_id)
        source_bytes = [pool.tensor(page.numa_id, page.slot_id, pool.manifest.page_bytes).clone()
                        for page in source.pages]
        installed, offloads = [], []
        original = d._pool_finish_loading

        def installed_kv(ctx):
            installed.append((ctx.cache_policy, ctx.decode_prefix_len,
                              snapshot(d.s, ctx.req, len(TARGET))))
            return original(ctx)

        monkeypatch.setattr(d, "_pool_finish_loading", installed_kv)
        monkeypatch.setattr(d.dram_controller, "offload", offloads.append)
        descriptors, _, _ = complete(p, d, TARGET, policy=RecomputeRequestPolicy(), busy=2)
        assert len(descriptors) == 3 and all(item.version == 2 for item in descriptors)
        assert all(item.cache_policy == "REQUEST_ONLY" for item in descriptors)
        assert all(set(item.page_kinds) == {"REQUEST_TEMP"} for item in descriptors)
        assert trace["source_released_in_forward"] == [True] and trace["relocations"]
        assert len(installed) == 1 and installed[0][:2] == ("REQUEST_ONLY", 0)
        for actual, expected in zip(installed[0][2], trace["forwards"][0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not offloads
        assert baseline == [s.s.cache_manager.prefix_cache.size_info.total_size for s in (p, d)]
        for page, expected in zip(source.pages, source_bytes, strict=True):
            assert torch.equal(pool.tensor(page.numa_id, page.slot_id, pool.manifest.page_bytes), expected)
        assert all(directory.lookup_prefix([page.page_hash]) == [] for page in descriptors[-1].pages)


def test_no_content_hit_falls_back_to_v1_accurate_prefill(cpu_radix_compare):  # noqa: F811
    with recompute_cluster() as (p, d, directory, _, trace):
        descriptors, _, _ = complete(p, d, TARGET, policy=RecomputeRequestPolicy())
        assert len(descriptors) == 1 and descriptors[0].version == 1
        assert not trace["forwards"] and directory.health()["fragment_source_reserved_pages"] == 0
        assert d.s.cache_manager.prefix_cache.size_info.total_size >= 256


def test_disabled_recompute_rejected_before_any_directory_or_gpu_allocation(cpu_radix_compare):  # noqa: F811
    with recompute_cluster(enabled=False) as (p, d, directory, _, _):
        request = StartRequest(str(uuid4()), 0, TARGET, 4, True)
        pc = ServiceChannel(p, (p, d))
        pc.send({"op": RECOMPUTE_PREFILL_OP, "request": request.to_object(),
                 "policy": RecomputeRequestPolicy().to_object()})
        try:
            with pytest.raises(RemoteWorkerError, match="disabled"):
                response(pc, "pool_handoff")
        finally:
            pc.close()
        assert directory.health()["allocations"] == 0
        assert not p.contexts and p.s.table_manager.available_size == 4


@pytest.mark.parametrize("failure", ["cancel_before_copy", "forward_error", "cancel_after_first"])
def test_recompute_cancel_and_failure_reclaim_sources_outputs_and_private_gpu_pages(cpu_radix_compare, failure):  # noqa: F811
    with recompute_cluster() as (p, d, directory, _, trace):
        complete(p, d, SOURCE)
        free = p.s.cache_manager.available_size
        if failure == "cancel_before_copy":
            request = StartRequest(str(uuid4()), 0, TARGET, 4, True)
            pc = ServiceChannel(p, (p, d))
            pc.send({"op": RECOMPUTE_PREFILL_OP, "request": request.to_object(),
                     "policy": RecomputeRequestPolicy().to_object()})
            until(lambda: any(ctx.phase == "pool_fragment_loading" for ctx in p.contexts.values()),
                  step=lambda: (p.step(), d.step()))
            assert directory.health()["fragment_source_reserved_pages"] == 16
            pc.close()
        else:
            if failure == "forward_error":
                def broken(batch, plan):
                    raise RuntimeError("injected recompute forward failure")
                p.s.recompute_forward = broken
            stream, pc, _, _ = run_stream(p, d, TARGET, policy=RecomputeRequestPolicy())
            try:
                if failure == "forward_error":
                    with pytest.raises(RemoteWorkerError, match="injected recompute"):
                        next(stream)
                else:
                    next(stream)
                    assert directory.health()["temporary_pages"] == 18
            finally:
                stream.close()
                pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
        assert directory.health()["fragment_source_reserved_pages"] == 0
        assert directory.health()["handoff_reserved_pages"] == directory.health()["temporary_pages"] == 0
        assert p.s.cache_manager.available_size == free
        assert p.s.table_manager.available_size == 4
