"""Source reads are released after their DMA fence, before model completion."""

import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
from minisgl.disagg.fragment_copy import FragmentReadRelease


class Completion:
    def __init__(self):
        self.ready = False
        self.queries = 0

    def query(self):
        self.queries += 1
        return self.ready


class Client:
    def __init__(self, outcomes=(True,)):
        self.outcomes = iter(outcomes)
        self.calls = []
        self.entered = threading.Event()
        self.respond = threading.Event()
        self.respond.set()

    def finish_fragment_reads(self, grant_id, *, drained=True):
        self.calls.append((grant_id, drained))
        self.entered.set()
        if not self.respond.wait(2):
            raise TimeoutError("test did not allow the RPC reply")
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def finish(release, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if release.poll():
            return
        time.sleep(0.001)
    pytest.fail("source release did not receive its acknowledgement")


def test_no_rpc_or_worker_before_the_completion_fence():
    event, client = Completion(), Client()
    release = FragmentReadRelease(client, "grant", event)
    assert not release.poll()
    assert not release.close(timeout=0)
    assert not release.released and not release.pending
    assert release.attempts == 0 and not client.calls
    event.ready = True
    finish(release)
    assert release.close()


def test_ready_starts_one_async_rpc_without_waiting_for_forward_or_reply():
    event, client = Completion(), Client()
    event.ready = True
    client.respond.clear()
    release = FragmentReadRelease(client, "grant", event)
    try:
        assert not release.poll()
        assert client.entered.wait(1)
        for _ in range(20):
            assert not release.poll()
        assert release.pending and not release.released
        assert release.attempts == 1 and client.calls == [("grant", True)]
        assert not release.close(timeout=0.002)
    finally:
        client.respond.set()
        finish(release)
        assert release.close()
    assert release.poll() and release.close()
    assert client.calls == [("grant", True)]


def test_failed_rpc_retains_ownership_until_ack_and_can_be_retried():
    event, client = Completion(), Client((OSError("reply lost"), True))
    event.ready = True
    release = FragmentReadRelease(client, "grant", event)
    assert not release.poll()
    assert client.entered.wait(1)
    deadline = time.monotonic() + 2
    while release.last_error is None and time.monotonic() < deadline:
        release.poll()
        time.sleep(0.001)
    assert isinstance(release.last_error, OSError)
    assert not release.released and release.attempts == 1
    # The completed DMA fence stays valid even if the Event object is later reused.
    event.ready = False
    finish(release)
    assert release.attempts == 2 and client.calls == [("grant", True)] * 2
    assert release.last_error is None and release.close()


@pytest.mark.parametrize("reply", [False, None, {"status": "pending"}])
def test_only_an_explicit_acknowledgement_returns_source_credits(reply):
    event, client = Completion(), Client((reply, True))
    event.ready = True
    release = FragmentReadRelease(client, "grant", event)
    release.poll()
    deadline = time.monotonic() + 2
    while release.last_error is None and time.monotonic() < deadline:
        release.poll()
        time.sleep(0.001)
    assert isinstance(release.last_error, RuntimeError)
    assert not release.released
    finish(release)
    assert release.close()


def test_timeout_preserves_strong_source_references_until_acknowledged():
    class Resource:
        pass

    source = Resource()
    reference = weakref.ref(source)
    event, client = Completion(), Client()
    release = FragmentReadRelease(client, "grant", event, resources=(source,))
    del source
    gc.collect()
    assert not release.close(timeout=0.002)
    assert reference() is not None and not client.calls
    event.ready = True
    client.respond.clear()
    release.poll()
    assert client.entered.wait(1)
    assert reference() is not None and not release.close(timeout=0)
    client.respond.set()
    finish(release)
    gc.collect()
    assert reference() is None and release.close()


def test_borrowed_executor_remains_available_after_close():
    event, client = Completion(), Client()
    event.ready = True
    with ThreadPoolExecutor(max_workers=1) as executor:
        release = FragmentReadRelease(client, "grant", event, executor=executor)
        finish(release)
        assert release.close()
        assert executor.submit(lambda: 7).result(timeout=1) == 7


def test_event_query_failure_is_not_a_dma_completion_proof():
    class BrokenEvent:
        def query(self):
            raise RuntimeError("event query failed")

    client = Client()
    release = FragmentReadRelease(client, "grant", BrokenEvent())
    with pytest.raises(RuntimeError, match="event query failed"):
        release.poll()
    assert not client.calls and release.attempts == 0


@pytest.mark.parametrize("timeout", [-1, float("inf"), float("nan"), True])
def test_invalid_drain_timeout_is_rejected(timeout):
    release = FragmentReadRelease(Client(), "grant", Completion())
    with pytest.raises(ValueError, match="timeout"):
        release.close(timeout=timeout)
