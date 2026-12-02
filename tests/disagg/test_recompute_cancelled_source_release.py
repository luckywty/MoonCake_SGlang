"""Cancelled batch members return fenced source grants while compute runs."""

import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from minisgl.disagg.fragment_copy import FragmentReadRelease
from minisgl.disagg.service import WorkerService


class InlineExecutor:
    """Deterministically complete RPC futures without adding test threads."""

    def submit(self, callback, *args, **kwargs):
        future = Future()
        try:
            future.set_result(callback(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future


def fail_progress(*args, **kwargs):
    pytest.fail("pending compute must not progress or free the cancelled request")


@pytest.mark.parametrize("first_reply", [OSError("lost release ACK"), False])
def test_cancelled_member_retries_only_its_fenced_source_release_during_compute(first_reply):
    replies, calls = iter((first_reply, True)), []

    def release(grant_id, *, drained):
        calls.append((grant_id, drained))
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    client = SimpleNamespace(finish_fragment_reads=release)
    dma_event = SimpleNamespace(query=lambda: True)
    source = FragmentReadRelease(client, "source-grant", dma_event, executor=InlineExecutor())
    session = SimpleNamespace(cancelled=threading.Event())
    private_pages, req = object(), object()
    ctx = SimpleNamespace(pool_future=None, phase="pool_recompute_computing", session=session,
                          fragment_grant="source-grant", fragment_release=source,
                          req=req, allocated=32, private_pages=private_pages)
    service = WorkerService.__new__(WorkerService)
    service.contexts = {object(): ctx}
    service._pool_progress_context = fail_progress
    service._free_pages = service._cancel = service._remove = fail_progress

    # H2D completion already started release independently of the forward;
    # this first poll submits an RPC whose failure/negative reply is pending.
    service._fragment_release_progress(ctx)
    assert calls == [("source-grant", True)] and not source.released
    session.cancelled.set()
    for _ in range(3):
        service._pool_progress(compute_pending=True)

    assert calls == [("source-grant", True)] * 2
    assert source.released and source.attempts == 2
    assert ctx.fragment_grant is None and ctx.fragment_release is None
    assert ctx.phase == "pool_recompute_computing"
    assert ctx.req is req and ctx.allocated == 32 and ctx.private_pages is private_pages


def test_cancelled_member_cannot_release_a_source_before_its_own_dma_fence():
    calls = []
    source = FragmentReadRelease(
        SimpleNamespace(finish_fragment_reads=lambda *args, **kwargs: calls.append(args)),
        "source-grant", SimpleNamespace(query=lambda: False), executor=InlineExecutor())
    session = SimpleNamespace(cancelled=threading.Event())
    session.cancelled.set()
    ctx = SimpleNamespace(pool_future=None, phase="pool_recompute_computing", session=session,
                          fragment_grant="source-grant", fragment_release=source)
    service = WorkerService.__new__(WorkerService)
    service.contexts = {object(): ctx}
    service._pool_progress_context = fail_progress
    service._free_pages = service._cancel = service._remove = fail_progress

    service._pool_progress(compute_pending=True)

    assert not calls and source.attempts == 0 and not source.released
    assert ctx.fragment_grant == "source-grant" and ctx.fragment_release is source
