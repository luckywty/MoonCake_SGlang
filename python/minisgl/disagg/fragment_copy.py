"""Source-read completion control for explicitly enabled recompute callers.

This module does not submit GPU copies or register a serving path. A caller
records one event after every H2D read of a grant's source pages and keeps the
controller alive until ``close()`` succeeds. Neither cancellation nor an RPC
timeout is a DMA fence.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from typing import Protocol


class _CompletionEvent(Protocol):
    def query(self) -> bool: ...


class _FragmentClient(Protocol):
    def finish_fragment_reads(self, grant_id: str, *, drained: bool = True) -> bool: ...


class FragmentReadRelease:
    """Return source-reader credits as soon as their H2D fence completes.

    ``poll()`` is driven by a single service thread and never waits for a GPU
    event or RPC. It submits the release independently of model-forward
    completion. A failed or missing acknowledgement keeps ownership pending;
    a later poll retries the same grant using the directory client's replay
    semantics. Callers control retry cadence through their polling schedule.

    Args:
        client: Directory client belonging to the grant's fixed source owner.
        grant_id: The source-read grant, distinct from the output handoff token.
        completion_event: Fixed event recorded after all source H2D reads.
        resources: Strong references to buffers/leases needed until completion.
        executor: Optional shared explicit executor. Otherwise one worker is
            created lazily, after the DMA fence, and closed by ``close()``.

    A ``False`` close result leaves this object and its resources live. The
    caller must retain it and continue progressing it; dropping it is not a
    supported cancellation mechanism. The caller must also retain a borrowed
    executor/client until the acknowledgement arrives. No global worker or
    background polling loop is created.
    """

    def __init__(
        self,
        client: _FragmentClient,
        grant_id: str,
        completion_event: _CompletionEvent,
        *,
        resources: tuple[object, ...] = (),
        executor: Executor | None = None,
    ) -> None:
        if not isinstance(grant_id, str) or not grant_id:
            raise ValueError("source-read grant_id must be a nonempty string")
        self._client = client
        self._grant_id = grant_id
        self._completion_event = completion_event
        self._resources = tuple(resources)
        self._executor = executor
        self._owns_executor = executor is None
        self._future: Future[bool] | None = None
        self._drained = False
        self.released = False
        self.attempts = 0
        self.last_error: Exception | None = None

    @property
    def pending(self) -> bool:
        """Whether one submitted RPC still needs its result processed."""
        return self._future is not None

    def poll(self) -> bool:
        """Progress without blocking; return True only after directory ACK.

        Event-query errors propagate without releasing anything. RPC errors
        are retained in ``last_error``; the next poll can retry. A successful
        release remains idempotent even if the caller continues polling.
        """
        if self.released:
            return True
        if self._future is not None:
            if not self._future.done():
                return False
            future, self._future = self._future, None
            try:
                acknowledged = future.result()
            except Exception as error:
                self.last_error = error
                return False
            if acknowledged is not True:
                self.last_error = RuntimeError("source release did not receive a directory ACK")
                return False
            self.released = True
            self.last_error = None
            self._resources = ()
            return True
        if not self._drained:
            if not self._completion_event.query():
                return False
            self._drained = True
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fragment-release")
        self._future = self._executor.submit(
            self._client.finish_fragment_reads, self._grant_id, drained=True
        )
        self.attempts += 1
        return False

    def close(self, *, timeout: float = 0.0) -> bool:
        """Drain within a finite wall-clock timeout, preserving pending state.

        This method only queries the recorded event; it never converts timeout
        or cancellation into a completion proof. False means the caller must
        retain and progress the controller. A borrowed executor is never shut
        down. Once acknowledged, owned-worker shutdown does not wait on an
        outstanding RPC because its result has already completed.

        Raises:
            ValueError: timeout is not a finite nonnegative number.
        """
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be a finite nonnegative number")
        deadline = time.monotonic() + timeout
        while not self.poll():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.001, remaining))
        if self._owns_executor and self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        return True
