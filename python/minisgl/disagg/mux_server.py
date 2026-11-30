"""Server-side request demultiplexing; all GPU mutations stay on WorkerService."""

import queue
import select
import socket
import time
from collections import OrderedDict

from .multiplex import MUX_VERSION, envelope, unpack
from .protocol import check_transfer_id


def serve_multiplex(service, sock, channel, handshake, stopping):
    from .service import Session

    if (
        set(handshake) != {"op", "version", "request_id"}
        or type(handshake["version"]) is not int
        or handshake["version"] != MUX_VERSION
    ):
        raise ValueError("unsupported multiplex handshake")
    check_transfer_id(handshake["request_id"])
    channel.send(
        {"status": "multiplex", "version": MUX_VERSION, "request_id": handshake["request_id"]}
    )
    sessions, activity, recent = {}, {}, OrderedDict()
    wake_read = wake_write = None
    if isinstance(sock, socket.socket):
        wake_read, wake_write = socket.socketpair()
        wake_read.setblocking(False)
        wake_write.setblocking(False)

    def wakeup():
        try:
            wake_write.send(b"x")
        except (BlockingIOError, OSError):
            pass  # A full socket is already readable; closure races are harmless.

    def retire(request_id):
        sessions.pop(request_id, None)
        activity.pop(request_id, None)
        recent[request_id] = True
        while len(recent) > 4096:
            recent.popitem(last=False)

    try:
        while not stopping.is_set():
            more_output = False
            for request_id, session in list(sessions.items()):
                # Drain already available frames fairly before sleeping. A wake
                # can cover several tokens, so consuming only one strands output.
                for _ in range(32):
                    try:
                        message = session.outbox.get_nowait()
                    except queue.Empty:
                        break
                    terminal = session.done.is_set() and session.outbox.empty()
                    channel.send(envelope(request_id, message, terminal=terminal))
                    activity[request_id] = time.monotonic()
                    if terminal:
                        retire(request_id)
                        break
                if request_id not in sessions:
                    continue
                if not session.outbox.empty():
                    more_output = True
                elif session.done.is_set():
                    channel.send(envelope(request_id, {"status": "finished"}, terminal=True))
                    retire(request_id)
                elif time.monotonic() - activity[request_id] >= service.timeout:
                    session.cancelled.set()
                    session.emit(
                        {
                            "status": "error",
                            "code": "timeout",
                            "error": "request control deadline expired",
                        },
                        final=True,
                    )
            readers = [sock, wake_read] if wake_read is not None else [sock]
            idle_timeout = 0.1 if wake_read is not None or not sessions else 0.005
            readable, _, _ = select.select(readers, [], [], 0 if more_output else idle_timeout)
            if wake_read is not None and wake_read in readable:
                try:
                    while wake_read.recv(4096):
                        pass
                except BlockingIOError:
                    pass
            if sock not in readable:
                continue
            request_id, message, terminal = unpack(channel.receive())
            if terminal:
                raise ValueError("clients cannot declare server request completion")
            if request_id in recent:
                if message.get("op") != "cancel":
                    channel.send(
                        envelope(
                            request_id,
                            {
                                "status": "error",
                                "code": "failed",
                                "error": "request_id already completed",
                            },
                            terminal=True,
                        )
                    )
                continue
            session = sessions.get(request_id)
            if session is not None and message == {"op": "cancel", "transfer_id": request_id}:
                # The envelope identifies an admission attempt. Its handoff's
                # transfer_id may differ after a busy retry; cancellation still
                # belongs to this session, never a different request.
                if not session.done.is_set():
                    session.cancelled.set()
                continue
            if session is None:
                if message == {"op": "health"}:
                    channel.send(envelope(request_id, service.health(), terminal=True))
                    retire(request_id)
                    continue
                if message == {"op": "capabilities"}:
                    channel.send(envelope(request_id, service.capabilities(), terminal=True))
                    retire(request_id)
                    continue
                if message.get("op") in (
                    "prefix_sync",
                    "tier_sync",
                    "cache_commit",
                    "cache_abort",
                    "dram_pin",
                    "dram_unpin",
                ):
                    try:
                        reply = (
                            service.prefix_sync(message)
                            if message["op"] == "prefix_sync"
                            else service._dram_rpc(message)
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        reply = {"status": "error", "code": "failed", "error": str(exc)}
                    channel.send(envelope(request_id, reply, terminal=True))
                    retire(request_id)
                    continue
                if message.get("op") == "cancel":
                    continue
                if len(sessions) >= service.queue_limit:
                    channel.send(
                        envelope(
                            request_id,
                            {
                                "status": "error",
                                "code": "busy",
                                "error": "connection request budget is busy",
                            },
                            terminal=True,
                        )
                    )
                    retire(request_id)
                    continue
                session = Session(
                    service.output_limit,
                    request_id=request_id,
                    wakeup=wakeup if wake_write is not None else None,
                )
                sessions[request_id] = session
            activity[request_id] = time.monotonic()
            service.submit(session, message)
    finally:
        for session in sessions.values():
            session.cancelled.set()
        if wake_read is not None:
            wake_read.close()
            wake_write.close()
