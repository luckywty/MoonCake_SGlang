"""Two-instance asynchronous HTTP/SSE proxy; holds inflight ownership until stream closes."""

from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import suppress

from common import PROTOCOL, get_json, http_request
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask


class DPProxy:
    def __init__(self, backends, policy="least-inflight", *, timeout=300, transport=http_request):
        if policy not in ("least-inflight", "round-robin") or not backends:
            raise ValueError("Invalid DP proxy policy/backends")
        self.backends, self.policy, self.timeout = backends, policy, timeout
        self.transport = transport
        self.inflight, self.dispatched = [0] * len(backends), [0] * len(backends)
        self.cursor, self.lock = 0, asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            order = [(self.cursor + i) % len(self.backends) for i in range(len(self.backends))]
            chosen = (
                min(order, key=lambda i: self.inflight[i])
                if self.policy == "least-inflight"
                else order[0]
            )
            self.cursor = (chosen + 1) % len(self.backends)
            self.inflight[chosen] += 1
            self.dispatched[chosen] += 1
            return chosen

    async def release(self, chosen):
        async with self.lock:
            self.inflight[chosen] -= 1

    async def forward(self, body):
        chosen = await self.acquire()
        connection = self.transport(
            self.backends[chosen].rstrip("/") + "/v1/chat/completions",
            method="POST",
            body=body,
            timeout=self.timeout,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        try:
            response = await connection.__aenter__()
        except BaseException:
            await self.release(chosen)
            raise
        if response.status != 200:
            try:
                return Response(
                    await response.body(),
                    status_code=response.status,
                    media_type=response.headers.get("content-type", "application/json"),
                )
            finally:
                await connection.__aexit__(None, None, None)
                await self.release(chosen)

        closed = False

        async def finish():
            nonlocal closed
            if closed:
                return
            closed = True
            try:
                await connection.__aexit__(None, None, None)
            finally:
                await self.release(chosen)

        async def stream():
            try:
                async for chunk in response.chunks():
                    yield chunk
            finally:
                await finish()

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Bench-Backend": str(chosen)},
            background=BackgroundTask(finish),
        )


def create_app(proxy):
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        try:
            return await proxy.forward(await request.body())
        except (OSError, ValueError, EOFError, asyncio.TimeoutError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)

    @app.get("/health")
    async def health():
        results = await asyncio.gather(
            *(get_json(url.rstrip("/") + "/health") for url in proxy.backends),
            return_exceptions=True,
        )
        ready = all(
            isinstance(r, dict) and r.get("status") == "ready" and r.get("protocol") == PROTOCOL
            for r in results
        )
        return JSONResponse(
            {
                "status": "ready" if ready else "unavailable",
                "protocol": PROTOCOL,
                "policy": proxy.policy,
                "inflight": list(proxy.inflight),
                "dispatched": list(proxy.dispatched),
                "backends": [str(r) if isinstance(r, BaseException) else r for r in results],
            },
            status_code=200 if ready else 503,
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", required=True)
    parser.add_argument(
        "--policy", choices=("least-inflight", "round-robin"), default="least-inflight"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1940)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--cpus")
    args = parser.parse_args()
    if args.cpus:
        os.sched_setaffinity(0, {int(c) for c in args.cpus.split(",")})
    import uvicorn

    with suppress(KeyboardInterrupt):
        uvicorn.run(
            create_app(DPProxy(args.backends, args.policy, timeout=args.timeout)),
            host=args.host,
            port=args.port,
            log_level="warning",
            timeout_graceful_shutdown=10,
        )


if __name__ == "__main__":
    main()
