#!/usr/bin/env python3
"""P5 raw-token SSE adapter for an existing host-local shared-pool P/D pair.

This process loads no model, initializes no CUDA context, and never changes
Worker configuration. Its explicit thread pool and admission limit are part
of the measured system. Actual handoff metadata comes only from P replies.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
import socket
import sys
import threading
from uuid import UUID, uuid4

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

PROTOCOL = "bench-recompute-system-v1"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--max-inflight-requests", type=int, default=32)
    parser.add_argument("--stream-workers", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser


def validate_request(value, *, max_seq_len, vocab_size):
    from minisgl.disagg.recompute_protocol import recompute_policy

    allowed = {"prompt_token_ids", "max_tokens", "temperature", "ignore_eos", "stream",
               "request_id", "recompute_policy", "force_full_prefill"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("unknown or invalid raw-token request fields")
    ids, count, rid = (value.get(key) for key in
                       ("prompt_token_ids", "max_tokens", "request_id"))
    if (not isinstance(ids, list) or not ids
            or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)):
        raise ValueError("prompt_token_ids must contain in-vocabulary integer IDs")
    if type(count) is not int or count < 1 or len(ids) + count > max_seq_len:
        raise ValueError("input plus output exceeds context or invalid max_tokens")
    if (type(value.get("temperature")) not in (int, float) or value["temperature"] != 0
            or value.get("ignore_eos") is not True or value.get("stream") is not True):
        raise ValueError("require temperature=0, ignore_eos=true and stream=true")
    if not isinstance(rid, str) or str(UUID(rid)) != rid:
        raise ValueError("request_id must be a canonical UUID")
    force_full = value.get("force_full_prefill", False)
    if type(force_full) is not bool or force_full and value.get("recompute_policy") is not None:
        raise ValueError("force_full_prefill requires a boolean and no recompute policy")
    return tuple(ids), count, rid, recompute_policy(value.get("recompute_policy"))


def rpc(endpoint, message, timeout):
    from minisgl.disagg.control import Channel, endpoint_address

    with socket.create_connection(endpoint_address(endpoint), timeout=timeout) as sock:
        channel = Channel(sock, timeout)
        channel.send(message)
        result = channel.receive()
    if result.get("status") == "error":
        raise RuntimeError(result.get("error", "Worker metadata RPC failed"))
    return result


class SharedPoolBackend:
    """A bounded stream bridge; every request owns its sockets and cancellation."""

    def __init__(self, args):
        self.args = args
        self.streams = self.directory = None
        self.vocab_size = None
        self.active = {}
        self.queue_slots = threading.BoundedSemaphore(args.max_inflight_requests)

    async def _peers(self):
        return await asyncio.gather(*(
            asyncio.to_thread(rpc, address, {"op": "health"}, min(self.args.timeout, 5.0))
            for address in (self.args.prefill, self.args.decode)))

    async def start(self):
        from minisgl.disagg.async_bridge import StreamExecutor
        from minisgl.disagg.prefix_hash import PrefixHashSpec
        from minisgl.disagg.shared_dram_directory import SharedDramClient
        from minisgl.disagg.shared_dram_pool import SharedDramManifest
        from minisgl.disagg.shared_dram_routing import compatible_history, shared_identity

        p, d = await self._peers()
        if (p.get("role") != "prefill" or d.get("role") != "decode"
                or any(peer.get("status") != "ready" for peer in (p, d))
                or any(peer.get("transfer_mode") != "shared_pool_handoff" for peer in (p, d))
                or shared_identity(p) is None or not compatible_history(p, d)
                or p.get("layout") != d.get("layout")
                or type(p.get("vocab_size")) is not int or p["vocab_size"] < 1
                or p["vocab_size"] != d.get("vocab_size")):
            raise ValueError("require ready model-compatible shared-pool P/D workers")
        self.p_health, self.d_health = p, d
        self.p_caps, self.d_caps = await asyncio.gather(*(
            asyncio.to_thread(rpc, address, {"op": "capabilities"}, min(self.args.timeout, 5.0))
            for address in (self.args.prefill, self.args.decode)))
        self.vocab_size = p["vocab_size"]
        info = p["shared_dram"]
        manifest = SharedDramManifest.from_json(Path(info["manifest"]).read_text())
        if (manifest.host_id, manifest.name) != shared_identity(p):
            raise ValueError("shared pool manifest identity changed")
        self.directory = SharedDramClient(
            manifest, domain_id=PrefixHashSpec(info["spec"]).domain_id,
            timeout=min(self.args.timeout, 5.0))
        self.streams = StreamExecutor(self.args.max_inflight_requests, self.args.stream_workers)

    async def health(self):
        workers = await self._peers()
        directory = await asyncio.to_thread(self.directory.call, "health")
        return {"status": "ready" if all(p.get("status") == "ready" for p in workers)
                else "unavailable", "workers": workers, "directory": directory,
                "active_requests": len(self.active), "vocab_size": self.vocab_size,
                "prefill_endpoint": self.args.prefill, "decode_endpoint": self.args.decode,
                "stream_workers": self.args.stream_workers,
                "max_inflight_requests": self.args.max_inflight_requests}

    async def reset_observations(self):
        reply = await asyncio.to_thread(rpc, self.args.decode,
            {"op": "decode_observation_reset"}, min(self.args.timeout, 5.0))
        if reply != {"status": "decode_observation_reset"}:
            raise ValueError("D did not acknowledge observation reset")
        return reply

    def _blocking_stream(self, ids, count, rid, policy, metadata, cancelled, *, force_full_prefill=False):
        from minisgl.disagg.client import response
        from minisgl.disagg.control import Channel, StartRequest, endpoint_address
        from minisgl.disagg.pool_handoff_client import stream_shared_pool
        from minisgl.disagg.pool_handoff_protocol import parse_handoff_descriptor

        request = StartRequest(rid, 0, ids, count, True)
        timings = metadata["pd_timings"]
        metadata.setdefault("copy_payloads", {})
        with socket.create_connection(endpoint_address(self.args.prefill),
                                      timeout=self.args.timeout) as sock:
            channel = Channel(sock, self.args.timeout, cancelled)

            class ObservedChannel:
                def send(self, value):
                    channel.send(value)

                def receive(self):
                    value = channel.receive()
                    if value.get("status") == "pool_handoff":
                        descriptor = parse_handoff_descriptor(value["descriptor"])
                        if descriptor.request != request:
                            raise ValueError("observed handoff belongs to another request")
                        metadata.update(handoff_version=descriptor.version,
                            cache_policy=getattr(descriptor, "cache_policy", "EXACT"),
                            diagnostics=getattr(descriptor, "diagnostics", None)
                                or value.get("recompute_diagnostics"),
                            logical_kv_bytes=len(ids) * descriptor.layout.bytes_per_token)
                        metadata["copy_payloads"].update(value.get("copy_payloads", {}))
                    return value

            def admit(descriptor, remaining):
                deadline = min(self.args.timeout, remaining)
                d_sock = socket.create_connection(endpoint_address(self.args.decode), timeout=deadline)
                d_channel = Channel(d_sock, deadline, cancelled)
                try:
                    d_channel.send({"op": "admit_from_shared_pool", "attempt_id": str(uuid4()),
                                    "descriptor": descriptor.to_object()})
                    admitted = response(d_channel, "admitted")
                    if admitted.get("transfer_id") != rid:
                        raise ValueError("D acknowledged another request")
                    return d_channel
                except BaseException:
                    d_sock.close()
                    raise

            iterator = stream_shared_pool(request, ObservedChannel(), self.p_health["shared_dram"],
                admit, timeout=self.args.timeout, queue_timeout=self.args.timeout, backoff=0.01,
                queue_slots=self.queue_slots, cancel=cancelled, timings=timings,
                directory=self.directory, recompute_policy=policy,
                force_full_prefill=force_full_prefill,
                prefill_capabilities=self.p_caps.get("handoff_capabilities"),
                decode_capabilities=self.d_caps.get("handoff_capabilities"),
                copy_payloads=metadata["copy_payloads"])
            try:
                yield from iterator
            finally:
                iterator.close()

    async def stream(self, ids, count, rid, policy, metadata, *, force_full_prefill=False):
        cancelled, lock = threading.Event(), threading.Lock()
        self.active[rid] = cancelled
        metadata.update(version=1, requested_policy=policy.to_object() if policy else None,
            p_worker_instance_id=self.p_health.get("instance_id"),
            d_worker_instance_id=self.d_health.get("instance_id"),
            p_memory_numa_id=self.p_health.get("numa_id"), d_memory_numa_id=self.d_health.get("numa_id"),
            pd_timings={}, copy_payloads={})
        iterator = self._blocking_stream(ids, count, rid, policy, metadata, cancelled,
            **({"force_full_prefill": True} if force_full_prefill else {}))
        sentinel = object()

        def pull():
            with lock:
                return next(iterator, sentinel)

        def close():
            with lock:
                iterator.close()

        try:
            while (token := await self.streams.run(pull)) is not sentinel:
                yield token
        finally:
            cancelled.set()
            cleanup = asyncio.create_task(self.streams.run(close))
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise
            finally:
                self.active.pop(rid, None)

    async def close(self):
        for cancelled in list(self.active.values()):
            cancelled.set()
        if self.streams is not None:
            await self.streams.close()
        if self.directory is not None:
            await asyncio.to_thread(self.directory.close, drained=True)


def create_app(backend, args):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    from starlette.background import BackgroundTask

    @asynccontextmanager
    async def lifespan(app):
        try:
            await backend.start()
            yield
        finally:
            await backend.close()

    app = FastAPI(lifespan=lifespan)
    active_ids = set()

    @app.get("/health")
    async def health():
        try:
            state = await backend.health()
            return JSONResponse({**state, "protocol": PROTOCOL, "max_seq_len": args.max_seq_len},
                                status_code=200 if state.get("status") == "ready" else 503)
        except Exception as error:
            return JSONResponse({"protocol": PROTOCOL, "status": "unavailable",
                                 "error": f"{type(error).__name__}: {error}"}, status_code=503)

    @app.post("/observations/reset")
    async def reset_observations():
        try:
            return JSONResponse(await backend.reset_observations())
        except Exception as error:
            return JSONResponse({"error": f"{type(error).__name__}: {error}"}, status_code=503)

    # Request is imported lazily to keep --help independent of FastAPI/CUDA.
    # With postponed annotations FastAPI must resolve this name in module globals.
    globals()["Request"] = Request

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        try:
            raw = await request.json()
            ids, count, rid, policy = validate_request(raw,
                max_seq_len=args.max_seq_len, vocab_size=backend.vocab_size)
        except (ValueError, TypeError, AttributeError) as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        if rid in active_ids or len(active_ids) >= args.max_inflight_requests:
            return JSONResponse({"error": "duplicate request_id or frontend admission full"},
                                status_code=429)
        active_ids.add(rid)
        metadata = {}
        iterator = backend.stream(ids, count, rid, policy, metadata,
            **({"force_full_prefill": True} if raw.get("force_full_prefill") else {}))
        closed = False

        async def finish():
            nonlocal closed
            if closed:
                return
            closed = True
            try:
                cleanup = asyncio.create_task(iterator.aclose())
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
            finally:
                active_ids.discard(rid)

        def event(value):
            return ("data: " + json.dumps(value, allow_nan=False) + "\n\n").encode()

        async def stream():
            index = 0
            try:
                async for token in iterator:
                    if type(token) is not int or not 0 <= token < backend.vocab_size or index >= count:
                        raise ValueError("Backend returned invalid or excess tokens")
                    yield event({"request_id": rid, "index": index, "token_id": token,
                                 "finished": index + 1 == count})
                    index += 1
                if index != count:
                    raise ValueError(f"Backend returned {index}/{count} tokens")
                if metadata.get("version") != 1 or metadata.get("handoff_version") not in (1, 2):
                    raise ValueError("Backend returned no observed handoff metadata")
                yield event({"benchmark_metadata": metadata})
                yield b"data: [DONE]\n\n"
            except Exception as error:
                if metadata.get("handoff_version") in (1, 2):
                    yield event({"benchmark_metadata": metadata})
                yield event({"error": f"{type(error).__name__}: {error}"})
                yield b"data: [DONE]\n\n"
            finally:
                await finish()

        return StreamingResponse(stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"}, background=BackgroundTask(finish))

    return app


def main(argv=None):
    args = build_parser().parse_args(argv)
    if (any(type(n) is not int or n < 1 for n in
            (args.max_seq_len, args.max_inflight_requests, args.stream_workers))
            or args.stream_workers < 2 * args.max_inflight_requests
            or not 0 < args.port < 65536 or not math.isfinite(args.timeout) or args.timeout <= 0):
        raise ValueError("positive limits/timeout required; stream workers must be >=2*inflight")
    from minisgl.disagg.control import endpoint_address
    endpoint_address(args.prefill)
    endpoint_address(args.decode)
    import uvicorn

    uvicorn.run(create_app(SharedPoolBackend(args), args), host=args.host, port=args.port,
                log_level="info", timeout_graceful_shutdown=args.timeout + 5)


if __name__ == "__main__":
    main()
