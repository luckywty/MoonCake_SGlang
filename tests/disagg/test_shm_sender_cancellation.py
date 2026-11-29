"""Drive the actual sender pump with a simulated clock and completed RPC futures."""

import queue
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from minisgl.disagg import layered_shm as module
from minisgl.disagg.layered_sender import LayeredSend
from minisgl.disagg.service import Session, WorkerService
from minisgl.disagg.transfer import TransferBackendUnavailable, TransferError


@pytest.mark.parametrize(
    "seal_at,drained,reason",
    [(0.25, True, None), (None, True, "producer"), (0.25, False, "peer")],
)
def test_cancel_waits_for_producer_and_reports_the_missing_barrier(
    monkeypatch, seal_at, drained, reason
):
    backend = object.__new__(module.LayeredShmBackend)
    backend.device, backend.timeout = torch.device("cpu"), 1
    backend._stop, backend._lock = threading.Event(), threading.RLock()
    backend._jobs, backend._batch_tasks = queue.Queue(), queue.Queue()
    backend._fatal = None
    backend.allocator = SimpleNamespace(reclaim_request=Mock())
    job = LayeredSend(backend, SimpleNamespace(transfer_id="request"), None, None)
    job.started, job.action, job.leases = 0, "notify", {}
    job.control = Future()
    job.control.set_exception(TransferError("injected ordinary RPC error"))
    backend._send_jobs = {"request": job}
    backend._jobs.put(job)
    now = [0.0]

    def submit(job, operation):
        assert operation == "shm_cancel"
        future = Future()
        future.set_result({"cancelled": True, "drained": drained, "completed": []})
        return future

    def tick(seconds):
        now[0] += 0.05
        if seal_at is not None and now[0] >= seal_at:
            job.seal(cancel=True)
        if not job._producer_done:
            assert not job.sources_done.is_set()
        if job.done.is_set():
            backend._stop.set()
        assert now[0] < 5, "pump failed to terminate within the simulated deadline"

    backend._submit = submit
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=tick))
    backend._pump()
    assert job.done.is_set() and not backend._send_jobs
    if reason is None:
        assert backend._fatal is None and job.sources_done.is_set()
        assert str(job.error) == "injected ordinary RPC error"
    else:
        assert reason in backend._fatal
        if drained:
            assert job.cancel_drained and not job._producer_done
            assert "peer did not prove H2D drain" not in backend._fatal
            assert not job.sources_done.is_set()


def test_producer_can_seal_while_independent_dram_readers_still_protect_source_kv():
    backend = SimpleNamespace(_batch_tasks=queue.Queue())
    job = LayeredSend(backend, None, None, None)
    source_req = object()
    ctx = SimpleNamespace(uid=1, req=source_req, job=job)
    service = object.__new__(WorkerService)
    service.s = SimpleNamespace(
        prefill_manager=SimpleNamespace(abort_req=Mock()),
        decode_manager=SimpleNamespace(remove_req=Mock()),
    )
    service._dram_can_free = Mock(return_value=False)
    service._free_pages = Mock()
    service._cancel(ctx)
    assert job._sealed and job.cancelled.is_set()
    assert backend._batch_tasks.get_nowait() == (None, job, None)
    assert not job._producer_done and not job.sources_done.is_set() and not job.done.is_set()
    assert ctx.req is source_req
    service._free_pages.assert_not_called()


@pytest.mark.parametrize("request_cancelled", [False, True])
def test_fatal_sender_failure_still_exits_instead_of_waiting_for_a_removed_job(request_cancelled):
    job = LayeredSend(SimpleNamespace(_batch_tasks=queue.Queue()), None, None, None)
    job.error = TransferBackendUnavailable("injected producer timeout after backend retire")
    job.cancelled.set()
    job.done.set()  # The fatal pump path has already removed this job from its active deque.
    session = Session()
    if request_cancelled:
        session.cancelled.set()
    ctx = SimpleNamespace(phase="prefill", job=job, session=session)
    service = object.__new__(WorkerService)
    service.contexts = {session: ctx}
    service._dram_progress, service._fail, service._cancel = Mock(), Mock(), Mock()
    with pytest.raises(TransferBackendUnavailable, match="producer timeout"):
        service._progress()
    service._fail.assert_not_called()
    service._cancel.assert_not_called()
    assert not job.sources_done.is_set()
