"""Admission rejects unsupported recompute before grants or GPU allocation."""

from types import SimpleNamespace
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from minisgl.disagg.pool_handoff_service import PoolHandoffServiceMixin
from minisgl.disagg.recompute_service import RecomputeServiceMixin
from minisgl.disagg.transfer import TransferBackendUnavailable


def test_disabled_service_rejects_before_any_resources():
    service = RecomputeServiceMixin()
    service.recompute_enabled = False
    with pytest.raises(ValueError, match="disabled"):
        service._check_recompute_request({})


def test_enabled_service_requires_complete_capabilities():
    service = RecomputeServiceMixin()
    service.recompute_enabled = True
    service.recompute_capabilities = {}
    with pytest.raises(ValueError):
        service._check_recompute_request({})


@pytest.mark.parametrize("drain_ok", [True, False])
def test_row_preparation_failure_recycles_once_or_retains_unfenced_pages(drain_ok):
    events = []
    handle = SimpleNamespace(cached_len=0)

    class TokenTable:
        def __setitem__(self, key, value):
            raise RuntimeError("injected token-copy failure")

    cache = SimpleNamespace(
        available_size=512,
        prefix_cache=SimpleNamespace(match_prefix=lambda ids: SimpleNamespace(cuda_handle=handle)),
        lock=lambda h: events.append("lock"), unlock=lambda h: events.append("unlock"),
        reserve_import=lambda *a, **k: torch.arange(32, dtype=torch.int32),
        _free=lambda slots: events.append("free_pages"),
    )
    ctx = SimpleNamespace(request=SimpleNamespace(prompt_ids=tuple(range(32))), req=None,
                          allocated=0, uid=1)
    service = RecomputeServiceMixin()
    service.s = SimpleNamespace(
        device=torch.device("cpu"), cache_manager=cache, token_pool=TokenTable(),
        table_manager=SimpleNamespace(available_size=1, allocate=lambda: 0,
                                      free=lambda row: events.append("free_row")))
    service.contexts = {1: ctx}
    service._aligned = lambda n: (n + 15) // 16 * 16

    def fence():
        events.append("fence")
        if not drain_ok:
            raise TransferBackendUnavailable("unknown completion")

    service._fence_failed_compute = fence
    with pytest.raises(RuntimeError if drain_ok else TransferBackendUnavailable):
        service._recompute_row(ctx)
    if drain_ok:
        assert ctx.req is None and ctx.allocated == 0
        assert events == ["lock", "fence", "free_pages", "unlock", "free_row"]
    else:
        assert ctx.req is not None and ctx.allocated == 32
        assert events == ["lock", "fence"]


def test_compute_wait_progresses_source_release_without_launching_next_forward():
    called = threading.Event()
    client = SimpleNamespace(finish_fragment_reads=lambda *a, **k: called.set() or True)
    ctx = SimpleNamespace(
        phase="pool_fragment_loading", fragment_grant="a" * 32, fragment_release=None,
        fragment_loading_started=time.monotonic(), pool_plan={"source_pages": []},
        pool_task=SimpleNamespace(progress=lambda: None, done=True, error=None),
        pool_future=None, enqueued_at=time.monotonic(),
        session=SimpleNamespace(cancelled=threading.Event()))
    service = PoolHandoffServiceMixin()
    service.contexts, service.timeout = {1: ctx}, 10
    service.dram_pool = SimpleNamespace(client=client)
    with ThreadPoolExecutor(max_workers=1) as executor:
        service.io = executor
        service._pool_progress(compute_pending=True)
        assert ctx.phase == "pool_recompute_ready" and called.wait(1)
        service._pool_progress(compute_pending=True)
        assert ctx.phase == "pool_recompute_ready"  # No new model call during another forward.
        if ctx.fragment_release is not None:
            assert ctx.fragment_release.close(timeout=1)
