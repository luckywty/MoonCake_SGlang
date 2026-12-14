"""P5 HTTP/SSE contracts with CPU fake inference; no GPU validation claims."""

import asyncio
import builtins
from contextlib import contextmanager
import json
import socket
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
import uvicorn
from tools.pd.bench_ab.common import get_json, http_request, sse_data
from tools.pd.bench_recompute import system_server as server


def payload(rid=None, **changes):
    return {"prompt_token_ids": [1, 2], "max_tokens": 3, "temperature": 0,
            "ignore_eos": True, "stream": True, "request_id": rid or str(uuid4()), **changes}


def options(**changes):
    return SimpleNamespace(prefill="127.0.0.1:30001", decode="127.0.0.1:30003",
        timeout=3, max_seq_len=256, max_inflight_requests=4, stream_workers=8, **changes)


class FakeBackend:
    vocab_size = 100

    def __init__(self, *, length_delta=0, delay=0.002, version=2):
        self.length_delta, self.delay, self.version = length_delta, delay, version
        self.calls, self.closed = [], threading.Event()

    async def start(self):
        pass

    async def close(self):
        pass

    async def health(self):
        return {"status": "ready", "workers": [{"role": "prefill"}, {"role": "decode"}],
                "directory": {"fragment_source_reserved_pages": 0}}

    async def reset_observations(self):
        return {"status": "decode_observation_reset"}

    async def stream(self, ids, count, rid, policy, metadata):
        self.calls.append((rid, policy))
        metadata.update(version=1, handoff_version=self.version,
            cache_policy="REQUEST_ONLY" if self.version == 2 else "EXACT",
            diagnostics={"version": 1, "metrics": {"batch_size": 2}} if self.version == 2 else None,
            pd_timings={"t_p_prefill": 0.001})
        try:
            for i in range(count + self.length_delta):
                await asyncio.sleep(self.delay)
                yield 10 + i
        finally:
            self.closed.set()


@contextmanager
def serve(backend, args=None):
    args = args or options()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    app = server.create_app(backend, args)
    runner = uvicorn.Server(uvicorn.Config(app, log_level="error", http="h11",
                                          timeout_graceful_shutdown=2))
    thread = threading.Thread(target=runner.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not runner.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("P5 mock frontend failed to start")
            time.sleep(0.01)
        yield url
    finally:
        runner.should_exit = True
        thread.join(5)
        listener.close()
        assert not thread.is_alive()


async def request(url, body):
    async with http_request(url + "/v1/chat/completions", method="POST",
            body=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
            timeout=3) as response:
        if response.status != 200:
            return response.status, json.loads((await response.body()).decode())
        return response.status, [data async for data in sse_data(response.chunks())]


@pytest.mark.parametrize("change", [
    {"prompt_token_ids": [True]}, {"max_tokens": True}, {"temperature": False},
    {"ignore_eos": False}, {"stream": False}, {"request_id": "invalid"},
    {"benchmark_metadata": {"handoff_version": 2}}, {"recompute_policy": {"ratio": 0.15}},
    {"prompt_token_ids": [1] * 255},
    {"force_full_prefill": 1},
    {"force_full_prefill": True, "recompute_policy": {
        "ratio": 1.0, "check_layer": 1, "min_hit_tokens": 256, "policy_version": 1}},
])
def test_strict_raw_request_rejects_invalid_or_forged_fields(change):
    with pytest.raises(ValueError):
        server.validate_request(payload(**change), max_seq_len=256, vocab_size=100)


@pytest.mark.parametrize("version", [1, 2])
def test_real_http_preserves_actual_v1_fallback_or_v2_metadata(version):
    backend = FakeBackend(version=version)
    policy = {"ratio": 0.15, "check_layer": 1, "min_hit_tokens": 256, "policy_version": 1}
    with serve(backend) as url:
        async def run():
            status, events = await request(url, payload(recompute_policy=policy))
            assert status == 200 and events[-1] == "[DONE]"
            parsed = [json.loads(e) for e in events[:-1]]
            assert [e["token_id"] for e in parsed[:-1]] == [10, 11, 12]
            metadata = parsed[-1]["benchmark_metadata"]
            assert metadata["handoff_version"] == version
            assert metadata["cache_policy"] == ("EXACT" if version == 1 else "REQUEST_ONLY")
            assert backend.calls[0][1].ratio == 0.15
            health = await get_json(url + "/health")
            assert health["protocol"] == server.PROTOCOL and "group" not in health
            async with http_request(url + "/observations/reset", method="POST", body=b"{}") as reply:
                assert json.loads(await reply.body()) == {"status": "decode_observation_reset"}
        asyncio.run(run())
    assert backend.closed.is_set()


@pytest.mark.parametrize("delta", [-1, 1])
def test_strict_length_error_retains_observed_metadata_and_partial_tokens(delta):
    with serve(FakeBackend(length_delta=delta)) as url:
        status, events = asyncio.run(request(url, payload()))
    assert status == 200 and events[-1] == "[DONE]"
    parsed = [json.loads(e) for e in events[:-1]]
    assert any("benchmark_metadata" in e for e in parsed)
    assert any("error" in e for e in parsed)
    assert sum("token_id" in e for e in parsed) == min(3, 3 + delta)


def test_disconnect_closes_iterator_and_releases_duplicate_and_overload_admission():
    backend = FakeBackend(delay=0.01)
    args = options()
    args.max_inflight_requests = 1
    with serve(backend, args) as url:
        async def run():
            first = payload(max_tokens=128)
            async with http_request(url + "/v1/chat/completions", method="POST",
                    body=json.dumps(first).encode(), headers={"Content-Type": "application/json"},
                    timeout=3) as response:
                async for data in sse_data(response.chunks()):
                    assert json.loads(data)["token_id"] == 10
                    break
                assert (await request(url, first))[0] == 429
                assert (await request(url, payload()))[0] == 429
            deadline = time.monotonic() + 2
            while not backend.closed.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert backend.closed.is_set()
            assert (await request(url, payload(first["request_id"])))[0] == 200
        asyncio.run(run())


def test_observed_channel_metadata_is_derived_from_real_descriptor_not_requested_policy(monkeypatch):
    from minisgl.disagg.control import StartRequest
    from minisgl.disagg.pool_handoff_protocol import HandoffDescriptor
    from minisgl.disagg.protocol import KVLayout
    from minisgl.disagg.shared_dram_pool import SharedPage
    from minisgl.disagg.recompute_protocol import RecomputeRequestPolicy
    import minisgl.disagg.control as control
    import minisgl.disagg.pool_handoff_client as pool_client

    rid, ids = str(uuid4()), (1, 2)
    descriptor = HandoffDescriptor(StartRequest(rid, 0, ids, 1, True),
        KVLayout("a" * 64, "float16", 2, 1, 2, 16), 10, None, (),
        SharedPage("b" * 64, 0, 0, 1), 2, "c" * 32, "host", "pool", "d" * 64, {})

    class Sock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Channel:
        def __init__(self, *args):
            pass

        def receive(self):
            return {"status": "pool_handoff", "descriptor": descriptor.to_object()}

    monkeypatch.setattr(server.socket, "create_connection", lambda *args, **kwargs: Sock())
    monkeypatch.setattr(control, "Channel", Channel)

    def stream(request, channel, *args, **kwargs):
        channel.receive()
        kwargs["timings"]["t_p_prefill"] = 0.02
        yield 10

    monkeypatch.setattr(pool_client, "stream_shared_pool", stream)
    backend = server.SharedPoolBackend(options())
    backend.p_health = {"shared_dram": {}}
    backend.p_caps = backend.d_caps = {}
    backend.directory = object()
    metadata = {"pd_timings": {}}
    assert list(backend._blocking_stream(ids, 1, rid, RecomputeRequestPolicy(), metadata,
                                        threading.Event())) == [10]
    assert metadata["handoff_version"] == 1 and metadata["cache_policy"] == "EXACT"
    assert metadata["diagnostics"] is None and metadata["pd_timings"]["t_p_prefill"] == 0.02
    assert metadata["logical_kv_bytes"] == 32


def test_help_does_not_import_torch_or_flashinfer(monkeypatch, capsys):
    original = builtins.__import__

    def cpu_import(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "flashinfer"):
            raise AssertionError("help must not initialize GPU imports")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", cpu_import)
    with pytest.raises(SystemExit) as error:
        server.main(["--help"])
    assert error.value.code == 0 and "--stream-workers" in capsys.readouterr().out


def test_real_stream_bridge_uses_sentinel_for_normal_generator_completion():
    from minisgl.disagg.async_bridge import StreamExecutor

    async def run():
        backend = server.SharedPoolBackend(options())
        backend.streams = StreamExecutor(4, 8)
        backend.p_health, backend.d_health = {"instance_id": "p"}, {"instance_id": "d"}

        def tokens(ids, count, rid, policy, metadata, cancelled):
            yield 10
            yield 11

        backend._blocking_stream = tokens
        try:
            metadata = {}
            assert [t async for t in backend.stream((1,), 2, "rid", None, metadata)] == [10, 11]
            assert metadata["p_worker_instance_id"] == "p"
            assert not backend.active
        finally:
            await backend.close()

    asyncio.run(run())


def test_real_stream_bridge_cancels_inflight_pull_before_lock_protected_close():
    from minisgl.disagg.async_bridge import StreamExecutor

    async def run():
        backend = server.SharedPoolBackend(options())
        backend.streams = StreamExecutor(4, 8)
        backend.p_health, backend.d_health = {}, {}
        entered, closed = threading.Event(), threading.Event()

        def tokens(ids, count, rid, policy, metadata, cancelled):
            try:
                yield 10
                entered.set()
                assert cancelled.wait(2), "the async cancellation did not reach blocking control"
                raise InterruptedError("cancelled while reading P/D")
            finally:
                closed.set()

        backend._blocking_stream = tokens

        async def consume():
            return [t async for t in backend.stream((1,), 2, "rid", None, {})]

        task = asyncio.create_task(consume())
        try:
            deadline = time.monotonic() + 1
            while not entered.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.001)
            assert entered.is_set()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert closed.is_set() and not backend.active
        finally:
            await backend.close()

    asyncio.run(run())
