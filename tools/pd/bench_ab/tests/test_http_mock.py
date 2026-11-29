"""Local HTTP/SSE integration with a fake backend; no inference or GPU required."""

import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import uvicorn
from common import OFFICIAL_SHA, get_json, http_request, sse_data
from dp_proxy import DPProxy
from dp_proxy import create_app as proxy_app
from token_server import create_app as token_app
from workload_client import Job, measure


class Backend:
    def __init__(self, delay=0.002):
        self.calls, self.cancelled, self.delay = [], threading.Event(), delay

    async def start(self):
        pass

    async def close(self):
        pass

    async def health(self):
        return {"status": "ready", "active_requests": 0}

    async def stream(self, ids, count, rid):
        from minisgl.disagg.control import StartRequest

        StartRequest(rid, 0, tuple(ids), count, True)
        self.calls.append(rid)
        completed = False
        try:
            for i in range(count):
                await asyncio.sleep(self.delay)
                yield 10 + i
            completed = True
        finally:
            if not completed:
                self.cancelled.set()


@contextmanager
def serve(app):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="error", http="h11", timeout_graceful_shutdown=2)
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("Mock HTTP server did not start")
            time.sleep(0.01)
        yield url
    finally:
        server.should_exit = True
        thread.join(5)
        listener.close()
        assert not thread.is_alive()


def app_for(backend, kind="unified"):
    return token_app(
        backend,
        SimpleNamespace(
            kind=kind,
            source_sha=OFFICIAL_SHA,
            repo="/mock/official",
            model_path="/mock/model",
            max_seq_len=256,
            max_running_requests=16,
            vocab_size=1000,
        ),
    )


@pytest.mark.parametrize("policy", ["least-inflight", "round-robin"])
def test_actual_http_proxy_and_raw_sse_client_roundtrip_with_mock_inference(policy):
    a, b = Backend(), Backend()
    with serve(app_for(a)) as url_a, serve(app_for(b)) as url_b:
        proxy = DPProxy([url_a, url_b], policy)
        with serve(proxy_app(proxy)) as url:

            async def run():
                records = await asyncio.gather(
                    *(
                        measure(
                            url,
                            Job(f"request-{i}", [1, 2], 3),
                            group="a",
                            experiment="e0",
                            level=0,
                            phase="gate",
                            origin=time.perf_counter(),
                            timeout=3,
                        )
                        for i in range(4)
                    )
                )
                assert all(r["ok"] and r["token_ids"] == [10, 11, 12] for r in records)
                await asyncio.sleep(0.05)
                health = await get_json(url + "/health")
                assert health["inflight"] == [0, 0]
                assert sum(health["dispatched"]) == 4 and len(a.calls) == len(b.calls) == 2

            asyncio.run(run())


def test_actual_downstream_disconnect_closes_mock_backend_iterator():
    backend = Backend(0.02)
    with serve(app_for(backend)) as url:

        async def run():
            body = json.dumps(
                {
                    "prompt_token_ids": [1],
                    "max_tokens": 128,
                    "temperature": 0,
                    "ignore_eos": True,
                    "stream": True,
                    "request_id": "12345678-1234-4234-8234-123456789abc",
                }
            ).encode()
            async with http_request(
                url + "/v1/chat/completions",
                method="POST",
                body=body,
                headers={"Content-Type": "application/json"},
            ) as response:
                async for data in sse_data(response.chunks()):
                    assert json.loads(data)["token_id"] == 10
                    break
            deadline = time.monotonic() + 2
            while not backend.cancelled.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert backend.cancelled.is_set()

        asyncio.run(run())


@pytest.mark.parametrize("kind", ["unified", "pd"])
@pytest.mark.parametrize(
    "rid", ["12345678123442348234123456789abc", "12345678-1234-4234-8234-123456789ABC"]
)
def test_http_rejects_noncanonical_uuid_before_calling_backend(kind, rid):
    backend = Backend()
    with serve(app_for(backend, kind)) as url:

        async def run():
            body = json.dumps(
                {
                    "prompt_token_ids": [1],
                    "max_tokens": 3,
                    "temperature": 0,
                    "ignore_eos": True,
                    "stream": True,
                    "request_id": rid,
                }
            ).encode()
            async with http_request(
                url + "/v1/chat/completions", method="POST", body=body
            ) as response:
                assert response.status == 400
                assert "canonical UUID" in (await response.body()).decode()
            assert backend.calls == []

        asyncio.run(run())
