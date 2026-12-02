"""Request-only KV cannot enter accurate Radix, publishers, or live offload."""

from types import SimpleNamespace

import pytest
import torch
import minisgl.core as core
from minisgl.core import Req, SamplingParams
from minisgl.disagg.dram_service import DramServiceMixin
from minisgl.disagg.service import WorkerService
from minisgl.scheduler.cache import CacheManager
from minisgl.kvcache.radix_cache import RadixTreeNode


@pytest.fixture(autouse=True)
def cpu_context(monkeypatch):
    monkeypatch.setattr(core, "_GLOBAL_CTX", core.Context(16))

    def compare(node, ids):
        count = 0
        for left, right in zip(node._key.tolist(), ids.tolist()):
            if left != right:
                break
            count += 1
        return count

    monkeypatch.setattr(RadixTreeNode, "get_match_len", compare)


def manager():
    return CacheManager(8, 16, torch.zeros((4, 128), dtype=torch.int32), "radix")


def private_req(cache, *, row=0, handle=None, policy="REQUEST_ONLY"):
    if handle is None:
        handle = cache.prefix_cache.match_prefix(torch.empty(0, dtype=torch.int32)).cuda_handle
    cache.lock(handle)
    cache.reserve_import(row, 32 - handle.cached_len, start=handle.cached_len)
    req = Req(torch.arange(33, dtype=torch.int32), row, 32, 2, row,
              SamplingParams(), handle)
    req.cache_policy = policy
    return req


@pytest.mark.parametrize("finished,rebind", [(True, False), (False, False), (False, True)])
def test_shared_publication_entry_rejects_request_only_before_mutation(finished, rebind):
    cache = manager()
    req = private_req(cache)
    before = cache.page_table.clone()
    free = cache.free_slots.clone()
    with pytest.raises(ValueError, match="REQUEST_ONLY"):
        cache.cache_req(req, finished=finished, rebind=rebind)
    assert cache.prefix_cache.size_info.total_size == 0
    assert torch.equal(cache.page_table, before) and torch.equal(cache.free_slots, free)
    cache.discard_private(req, 32)
    cache.check_integrity()


@pytest.mark.parametrize("context_policy,req_policy", [("REQUEST_ONLY", "EXACT"),
                                                     ("EXACT", "REQUEST_ONLY")])
def test_successful_service_cleanup_discards_instead_of_publishing(context_policy, req_policy):
    published, discarded, freed = [], [], []
    service = WorkerService.__new__(WorkerService)
    service.is_prefill = service.decode_radix_cache = True
    service._dram_can_free = lambda ctx: True
    req = SimpleNamespace(table_idx=3, cache_policy=req_policy)
    service.s = SimpleNamespace(
        decode_manager=SimpleNamespace(remove_req=lambda req: None),
        cache_manager=SimpleNamespace(cache_req=lambda *a, **k: published.append((a, k)),
                                      discard_private=lambda *a: discarded.append(a)),
        table_manager=SimpleNamespace(free=freed.append),
    )
    ctx = SimpleNamespace(req=req, success=True, allocated=48, cache_policy=context_policy)
    assert service._free_pages(ctx)
    assert not published and discarded == [(req, 48)] and freed == [3] and ctx.req is None


def test_discard_preserves_accurate_prefix_and_another_active_reference():
    cache = manager()
    exact = private_req(cache, policy="EXACT")
    cache.cache_req(exact, finished=True)
    other = cache.prefix_cache.match_prefix(torch.arange(32, dtype=torch.int32)).cuda_handle
    cache.lock(other)
    borrowed = cache.prefix_cache.match_prefix(torch.arange(16, dtype=torch.int32)).cuda_handle
    req = private_req(cache, row=1, handle=borrowed)
    service = WorkerService.__new__(WorkerService)
    service.is_prefill, service.decode_radix_cache = True, False
    service._dram_can_free = lambda ctx: True
    service.s = SimpleNamespace(cache_manager=cache,
                               decode_manager=SimpleNamespace(remove_req=lambda req: None),
                               table_manager=SimpleNamespace(free=lambda row: None))
    ctx = SimpleNamespace(req=req, success=True, allocated=32, cache_policy="REQUEST_ONLY")
    assert service._free_pages(ctx)
    assert cache.prefix_cache.size_info.total_size == 32
    assert cache.prefix_cache.size_info.protected_size == 32
    cache.unlock(other)
    cache.check_integrity()


@pytest.mark.parametrize("stage", ["prompt", "decode"])
def test_request_only_never_offloads_new_prompt_or_decode_pages(stage):
    service = DramServiceMixin()
    calls = []
    service.pool_handoff, service.is_prefill = True, False
    service.dram_controller = SimpleNamespace(offload=calls.append)
    ctx = SimpleNamespace(cache_policy="REQUEST_ONLY", phase=stage,
                          req=SimpleNamespace(cache_policy="REQUEST_ONLY"), dram=object(),
                          session=SimpleNamespace(cancelled=SimpleNamespace(is_set=lambda: False)))
    service._stage_dram_live(ctx)
    assert not calls


def test_core_request_rejects_unknown_cache_policy():
    cache = manager()
    handle = cache.prefix_cache.match_prefix(torch.empty(0, dtype=torch.int32)).cuda_handle
    with pytest.raises(ValueError, match="cache policy"):
        Req(torch.arange(4, dtype=torch.int32), 0, 0, 2, 0, SamplingParams(), handle,
            cache_policy="unknown")


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("pending", [0, 1])
def test_controller_final_offload_cannot_bypass_request_only_policy(shared, pending):
    from minisgl.disagg.dram_controller import DramController
    from minisgl.disagg.shared_dram_controller import SharedDramController

    cls = SharedDramController if shared else DramController
    controller = cls.__new__(cls)
    ctx = SimpleNamespace(cache_policy="REQUEST_ONLY",
                          req=SimpleNamespace(cache_policy="REQUEST_ONLY", cached_len=32),
                          dram=SimpleNamespace(terminal=False, pending_writes=pending))
    assert controller.offload(ctx) is (pending == 0)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("context_policy,req_policy", [("REQUEST_ONLY", "EXACT"),
                                                       ("EXACT", "REQUEST_ONLY")])
def test_success_cleanup_never_even_starts_an_approximate_history_write(shared, context_policy, req_policy):
    service = DramServiceMixin()
    service.shared_history, service.pool_handoff, service.is_prefill = shared, False, False
    calls = []
    service.dram_controller = SimpleNamespace(offload=lambda ctx: calls.append(ctx) or True)
    ctx = SimpleNamespace(cache_policy=context_policy, req=SimpleNamespace(cache_policy=req_policy),
                          success=True, dram=SimpleNamespace(pending_writes=0),
                          shared_pin_future=None, restore_task=None, pull_future=None,
                          session=SimpleNamespace(cancelled=SimpleNamespace(is_set=lambda: False)))
    assert service._dram_can_free(ctx)
    assert not calls
