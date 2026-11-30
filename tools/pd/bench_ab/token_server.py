"""Benchmark-only raw-token HTTP adapters; inference implementations are never patched.

A uses the pinned upstream _run_scheduler and its real UserMsg/DetokenizeMsg queues.
B uses the project's RoutedPDClient and a bounded, spawned SHA-256 process pool.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import multiprocessing as mp
import os
import queue
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import UUID

from common import OFFICIAL_SHA, PROTOCOL
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask


def verify_minisgl_source(repo):
    """Check regular package origins or the first PEP 420 namespace search path."""
    import minisgl

    expected = Path(repo).resolve() / "python/minisgl"
    filename = getattr(minisgl, "__file__", None)
    if filename is not None:
        actual = Path(filename).resolve().parent
    else:
        locations = list(getattr(minisgl, "__path__", ()))
        actual = Path(locations[0]).resolve() if locations else None
    if actual != expected:
        raise RuntimeError(f"Wrong minisgl import: {actual}; expected {expected}")


def hash_ids(ids, manifest):
    from minisgl.disagg.prefix_hash import PrefixHashSpec, prepare_prefix

    return prepare_prefix(ids, PrefixHashSpec(manifest))


def worker_health(endpoint):
    import socket

    from minisgl.disagg.control import Channel, endpoint_address

    with socket.create_connection(endpoint_address(endpoint), timeout=5) as sock:
        channel = Channel(sock, 5)
        channel.send({"op": "health"})
        result = channel.receive()
    if result.get("status") != "ready":
        raise RuntimeError(f"Unready P/D worker: {result}")
    return result


def validate_request(value, *, max_seq_len, vocab_size):
    ids, count = value.get("prompt_token_ids"), value.get("max_tokens")
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
    ):
        raise ValueError("prompt_token_ids must be nonempty in-vocabulary integer IDs")
    if type(count) is not int or count < 1 or len(ids) + count > max_seq_len:
        raise ValueError("Input + output exceeds the configured context, or invalid max_tokens")
    if (
        value.get("temperature") != 0
        or value.get("ignore_eos") is not True
        or value.get("stream") is not True
    ):
        raise ValueError("Require temperature=0, ignore_eos=true, stream=true")
    rid = value.get("request_id")
    if not isinstance(rid, str) or str(UUID(rid)) != rid:
        raise ValueError("request_id must be a canonical UUID string")
    return ids, count, rid


def official_arguments(args):
    cli = [
        "--model-path",
        args.model_path,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--cuda-graph-max-bs",
        "0",
        "--attention-backend",
        "fi",
        "--page-size",
        str(args.page_size),
        "--max-running-requests",
        str(args.max_running_requests),
        "--max-prefill-length",
        str(args.max_prefill_length),
        "--max-seq-len-override",
        str(args.max_seq_len),
        "--cache-type",
        "radix",
        "--port",
        str(args.port),
    ]
    if args.num_pages is not None:
        cli += ["--num-pages", str(args.num_pages)]
    return cli


class NativeUnified:
    def __init__(self, args):
        self.args, self.pending, self.uid = args, {}, 0
        self.process = self.listener = self.send = self.recv = None

    async def start(self):
        import torch
        from minisgl.message import BaseBackendMsg, BaseTokenizerMsg
        from minisgl.server.args import parse_args
        from minisgl.server.launch import _run_scheduler
        from minisgl.utils import ZmqAsyncPullQueue, ZmqAsyncPushQueue

        args = self.args
        self.config, _ = parse_args(official_arguments(args))
        if torch.cuda.is_initialized():
            raise RuntimeError("Adapter parent must not initialize CUDA")
        self.send = ZmqAsyncPushQueue(self.config.zmq_backend_addr, False, BaseBackendMsg.encoder)
        self.recv = ZmqAsyncPullQueue(
            self.config.zmq_detokenizer_addr,
            self.config.tokenizer_create_addr,
            BaseTokenizerMsg.decoder,
        )
        ctx = mp.get_context("spawn")
        self.ack = ctx.Queue()
        self.process = ctx.Process(target=_run_scheduler, args=(self.config, self.ack))
        self.process.start()
        deadline = asyncio.get_running_loop().time() + args.startup_timeout
        while True:
            if not self.process.is_alive():
                raise RuntimeError(f"Official scheduler exited: {self.process.exitcode}")
            try:
                self.ack.get_nowait()
                break
            except queue.Empty:
                if asyncio.get_running_loop().time() > deadline:
                    raise TimeoutError("Official scheduler initialization timed out")
                await asyncio.sleep(0.1)
        self.listener = asyncio.create_task(self.listen())

    async def listen(self):
        from minisgl.message import BatchTokenizerMsg

        while True:
            message = await self.recv.get()
            replies = message.data if isinstance(message, BatchTokenizerMsg) else [message]
            for reply in replies:
                if reply.uid in self.pending:
                    self.pending[reply.uid].put_nowait((reply.next_token, reply.finished))

    async def stream(self, ids, count, rid):
        import torch
        from minisgl.core import SamplingParams
        from minisgl.env import ENV
        from minisgl.message import AbortBackendMsg, UserMsg

        uid, self.uid = self.uid, self.uid + 1
        output = self.pending[uid] = asyncio.Queue(count + 2)
        finished = False
        try:
            await self.send.put(
                UserMsg(
                    uid,
                    torch.tensor(ids, dtype=torch.int32),
                    SamplingParams(max_tokens=count, temperature=0, ignore_eos=True),
                )
            )
            overlap = not bool(ENV.DISABLE_OVERLAP_SCHEDULING)
            for index in range(count):
                token, backend_finished = await asyncio.wait_for(output.get(), self.args.timeout)
                last = index + 1 == count
                # Upstream advances device_len for N before processing host result N-1.
                # Its penultimate reply can be finished=True while the final ID is pending.
                early_overlap = overlap and index + 2 == count
                if backend_finished and not (last or early_overlap):
                    raise ValueError(
                        f"Official scheduler finished after {index + 1}/{count} tokens"
                    )
                if last and not backend_finished:
                    raise ValueError("Official scheduler did not mark the final token finished")
                finished = last
                yield int(token)
        finally:
            self.pending.pop(uid, None)
            if not finished and self.process.is_alive():
                await asyncio.wait_for(self.send.put(AbortBackendMsg(uid)), 2)

    async def health(self):
        from minisgl.env import ENV

        return {
            "status": "ready"
            if self.process
            and self.process.is_alive()
            and self.listener
            and not self.listener.done()
            else "unavailable",
            "scheduler_pid": self.process.pid if self.process else None,
            "active_requests": len(self.pending),
            "requested_num_pages": self.args.num_pages,
            "cuda_graph": False,
            "tp_size": 1,
            "attention_backend": "fi",
            "overlap_scheduling": not bool(ENV.DISABLE_OVERLAP_SCHEDULING),
        }

    async def close(self):
        from minisgl.message import ExitMsg

        if self.process and self.process.is_alive() and self.send:
            with suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(self.send.put(ExitMsg()), 2)
            await asyncio.to_thread(self.process.join, 15)
            if self.process.is_alive():
                self.process.terminate()
                await asyncio.to_thread(self.process.join, 5)
            if self.process.is_alive():
                self.process.kill()
                await asyncio.to_thread(self.process.join, 5)
        if self.listener:
            self.listener.cancel()
            with suppress(asyncio.CancelledError):
                await self.listener
        for connection in (self.send, self.recv):
            if connection:
                connection.socket.setsockopt(importlib.import_module("zmq").LINGER, 0)
                connection.stop()
        if hasattr(self, "config"):
            for address in (self.config.zmq_backend_addr, self.config.zmq_detokenizer_addr):
                Path(address.removeprefix("ipc://")).unlink(missing_ok=True)
        if hasattr(self, "ack"):
            self.ack.close()


class RoutedPD:
    def __init__(self, args):
        self.args, self.client, self.pool, self.observer = args, None, None, None
        self.slots = asyncio.BoundedSemaphore(args.max_running_requests * 2)
        self.request_timings = {}

    async def start(self):
        from minisgl.disagg.async_bridge import StreamExecutor
        from minisgl.disagg.routed_client import RoutedPDClient
        from minisgl.disagg.routing_policy import RoutingConfig

        self.streams = StreamExecutor(
            self.args.max_running_requests * 2, getattr(self.args, "pd_stream_workers", None)
        )

        self.pool = ProcessPoolExecutor(
            max_workers=self.args.hash_workers, mp_context=mp.get_context("spawn")
        )
        self.client = RoutedPDClient(
            [self.args.prefill],
            [self.args.decode],
            routing_seed=self.args.seed,
            timeout=self.args.timeout,
            ready_timeout=self.args.startup_timeout,
            max_inflight_requests=self.args.max_running_requests * 2,
            max_inflight_tokens=self.args.max_running_requests * 2 * self.args.max_seq_len,
            routing_config=RoutingConfig(policy="cache_aware", affinity_mode="balanced"),
            handoff_queue_timeout=getattr(self.args, "pd_handoff_queue_timeout", 120.0),
            handoff_backoff_ms=getattr(self.args, "pd_handoff_backoff_ms", 10.0),
            handoff_queue_size=getattr(self.args, "pd_handoff_queue_size", None),
        )
        await asyncio.to_thread(self.client.start)
        self.spec = self.client.prefix_spec()
        if self.spec is None:
            raise RuntimeError("cache_aware benchmark requires a real prefix hash domain")
        from minisgl.disagg.shared_dram_directory import SharedDramClient
        from minisgl.disagg.shared_dram_pool import SharedDramManifest

        health = await asyncio.to_thread(worker_health, self.args.prefill)
        manifest = SharedDramManifest.from_json(Path(health["shared_dram"]["manifest"]).read_text())
        self.observer = SharedDramClient(manifest, domain_id=self.spec.domain_id, timeout=5)

    async def stream(self, ids, count, rid):
        await self.slots.acquire()
        loop = asyncio.get_running_loop()
        try:
            future = self.pool.submit(hash_ids, tuple(ids), self.spec.manifest)
        except BaseException:
            self.slots.release()
            raise

        # A disconnected caller must not release an executing hash job's capacity.
        def release(_):
            try:
                loop.call_soon_threadsafe(self.slots.release)
            except RuntimeError:
                pass  # Application loop has closed; the executor still owns its job.

        future.add_done_callback(release)
        wrapped = asyncio.wrap_future(future)
        wrapped.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        try:
            prepared = await asyncio.shield(wrapped)
        except BaseException:
            future.cancel()  # Running jobs retain their admission slot until completion.
            raise
        cancelled, lock = threading.Event(), threading.Lock()
        timings = self.request_timings[rid] = {}
        iterator = self.client.stream(
            ids,
            count,
            ignore_eos=True,
            cancel=cancelled,
            request_id=rid,
            prepared_prefix=prepared,
            timings=timings,
        )

        def pull():
            with lock:
                return next(iterator, None)

        def close():
            with lock:
                iterator.close()

        try:
            while (token := await self.streams.run(pull)) is not None:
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
                if timings:
                    logging.getLogger(__name__).info(
                        "pd_request %s", json.dumps({"request_id": rid, **timings})
                    )

    async def health(self):
        workers = await asyncio.gather(
            *(asyncio.to_thread(worker_health, p) for p in (self.args.prefill, self.args.decode))
        )
        directory = await asyncio.to_thread(self.observer.call, "health")
        return {
            "status": "ready",
            "workers": workers,
            "directory": directory,
            "hash_workers": self.args.hash_workers,
            "routing_policy": "cache_aware",
            "affinity_mode": "balanced",
        }

    async def close(self):
        try:
            if self.client:
                await asyncio.to_thread(self.client.close)
        finally:
            try:
                if self.pool:
                    await asyncio.to_thread(self.pool.shutdown, wait=True, cancel_futures=True)
            finally:
                if self.observer:
                    await asyncio.to_thread(self.observer.close, drained=True)
                if hasattr(self, "streams"):
                    await self.streams.close()


def create_app(backend, args):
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
            return JSONResponse(
                {
                    **state,
                    "protocol": PROTOCOL,
                    "group": "a" if args.kind == "unified" else "b",
                    "source_sha": args.source_sha,
                    "source_path": args.repo,
                    "model_path": args.model_path,
                    "max_seq_len": args.max_seq_len,
                },
                status_code=200 if state["status"] == "ready" else 503,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            return JSONResponse({"status": "unavailable", "error": str(exc)}, status_code=503)

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        try:
            ids, count, rid = validate_request(
                await request.json(), max_seq_len=args.max_seq_len, vocab_size=args.vocab_size
            )
        except (ValueError, TypeError, AttributeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if rid in active_ids or len(active_ids) >= args.max_running_requests * 2:
            return JSONResponse(
                {"error": "duplicate request_id or frontend admission full"}, status_code=429
            )
        active_ids.add(rid)
        iterator = backend.stream(ids, count, rid)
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

        async def stream():
            index = 0
            try:
                async for token in iterator:
                    if index >= count:
                        raise ValueError("Backend returned too many tokens")
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "request_id": rid,
                                "index": index,
                                "token_id": token,
                                "finished": index + 1 == count,
                            }
                        )
                        + "\n\n"
                    ).encode()
                    index += 1
                if index != count:
                    raise ValueError(f"Backend returned {index}/{count} tokens")
                timings = getattr(backend, "request_timings", {}).get(rid)
                if timings:
                    yield ("data: " + json.dumps({"pd_timings": timings}) + "\n\n").encode()
                yield b"data: [DONE]\n\n"
            except Exception as exc:
                timings = getattr(backend, "request_timings", {}).get(rid)
                if timings:
                    yield ("data: " + json.dumps({"pd_timings": timings}) + "\n\n").encode()
                yield (
                    "data: " + json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n\n"
                ).encode()
                yield b"data: [DONE]\n\n"
            finally:
                await finish()
                getattr(backend, "request_timings", {}).pop(rid, None)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
            background=BackgroundTask(finish),
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("unified", "pd"), required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max-seq-len", type=int, default=9216)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--max-prefill-length", type=int, default=8192)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--num-pages", type=int)
    parser.add_argument("--hash-workers", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--pd-stream-workers", type=int)
    parser.add_argument("--pd-handoff-queue-timeout", type=float, default=120.0)
    parser.add_argument("--pd-handoff-backoff-ms", type=float, default=10.0)
    parser.add_argument("--pd-handoff-queue-size", type=int)
    parser.add_argument("--prefill", default="127.0.0.1:1919")
    parser.add_argument("--decode", default="127.0.0.1:1921")
    parser.add_argument("--cpus")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--startup-timeout", type=float, default=600)
    args = parser.parse_args()
    if args.cpus:
        os.sched_setaffinity(0, {int(c) for c in args.cpus.split(",")})
    verify_minisgl_source(args.repo)
    if args.kind == "unified" and args.source_sha != OFFICIAL_SHA:
        raise ValueError("Group A must use the exact pinned official source")
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    backend = NativeUnified(args) if args.kind == "unified" else RoutedPD(args)
    uvicorn.run(
        create_app(backend, args),
        host="127.0.0.1",
        port=args.port,
        log_level="warning",
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
