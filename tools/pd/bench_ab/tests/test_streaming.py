import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from common import HttpResponse, http_request, sse_data
from dp_proxy import DPProxy
from workload_client import Job, measure


class Reply:
    def __init__(self, chunks=(), status=200, error=None):
        self.parts, self.status, self.error = chunks, status, error
        self.headers = {"content-type": "text/event-stream"}
        self.read = 0

    async def chunks(self):
        for chunk in self.parts:
            self.read += 1
            yield chunk
        if self.error:
            raise self.error

    async def body(self):
        return b'{"error":"busy"}'


def test_proxy_streams_incrementally_and_holds_inflight_until_close():
    async def run():
        reply, released = Reply([b"data: one\n\n", b"data: two\n\n"]), []

        @asynccontextmanager
        async def transport(url, **kwargs):
            assert url == "http://a/v1/chat/completions"
            assert kwargs["body"] == b"original request"
            try:
                yield reply
            finally:
                released.append(True)

        proxy = DPProxy(["http://a", "http://b"], transport=transport)
        response = await proxy.forward(b"original request")
        assert reply.read == 0 and proxy.inflight == [1, 0]
        assert await response.body_iterator.__anext__() == b"data: one\n\n"
        assert reply.read == 1 and not released
        await response.body_iterator.aclose()  # Downstream disconnect.
        await response.background()  # Idempotent cleanup, including an unstarted stream.
        assert released == [True] and proxy.inflight == [0, 0]

    asyncio.run(run())


def test_proxy_closes_upstream_even_before_the_first_body_pull():
    async def run():
        closed = []

        @asynccontextmanager
        async def transport(*args, **kwargs):
            try:
                yield Reply([b"not read"])
            finally:
                closed.append(True)

        proxy = DPProxy(["http://a"], transport=transport)
        response = await proxy.forward(b"x")
        await response.background()
        assert closed == [True] and proxy.inflight == [0]

    asyncio.run(run())


@pytest.mark.parametrize("policy", ["least-inflight", "round-robin"])
def test_proxy_balances_ties_and_tracks_concurrent_ownership(policy):
    async def run():
        proxy = DPProxy(["a", "b"], policy)
        a, b = await proxy.acquire(), await proxy.acquire()
        assert (a, b) == (0, 1)
        await proxy.release(b)
        chosen = await proxy.acquire()
        assert chosen == (1 if policy == "least-inflight" else 0)
        await proxy.release(chosen)
        await proxy.release(a)
        assert proxy.inflight == [0, 0]

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["http", "connect", "partial"])
def test_proxy_failure_does_not_leak_inflight(kind):
    async def run():
        @asynccontextmanager
        async def transport(*args, **kwargs):
            if kind == "connect":
                raise OSError("refused")
            yield Reply(
                [b"first"],
                status=503 if kind == "http" else 200,
                error=EOFError("broken body") if kind == "partial" else None,
            )

        proxy = DPProxy(["a"], transport=transport)
        if kind == "connect":
            with pytest.raises(OSError):
                await proxy.forward(b"x")
        elif kind == "http":
            response = await proxy.forward(b"x")
            assert response.status_code == 503 and b"busy" in response.body
        else:
            response = await proxy.forward(b"x")
            assert await response.body_iterator.__anext__() == b"first"
            with pytest.raises(EOFError):
                await response.body_iterator.__anext__()
        assert proxy.inflight == [0]

    asyncio.run(run())


def test_sse_parser_handles_split_crlf_multiline_and_tcp_coalescing():
    async def run():
        wire = b': heartbeat\r\ndata: {"id":1}\r\n\r\ndata: first\ndata: second\n\ndata: [DONE]\n\n'

        async def chunks():
            for byte in wire:
                yield bytes([byte])

        assert [s async for s in sse_data(chunks())] == ['{"id":1}', "first\nsecond", "[DONE]"]

    asyncio.run(run())


class Writer:
    def __init__(self):
        self.data, self.closed = b"", False

    def write(self, data):
        self.data += data

    async def drain(self):
        pass

    def close(self):
        self.closed = True

    async def wait_closed(self):
        pass


def test_stdlib_http_reader_supports_chunked_streams_without_counting_http_chunks():
    async def run():
        reader = asyncio.StreamReader()
        reader.feed_data(b"3\r\nabc\r\n2;extension=x\r\nde\r\n0\r\nX-Trailer: yes\r\n\r\n")
        reader.feed_eof()
        writer = Writer()
        response = HttpResponse(reader, writer, 200, {"transfer-encoding": "chunked"}, 1)
        assert await response.body() == b"abcde"
        await response.close()
        assert writer.closed

    asyncio.run(run())


def test_http_request_uses_content_length_identity_encoding_and_closes(monkeypatch):
    async def run():
        reader, writer = asyncio.StreamReader(), Writer()
        reader.feed_data(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
        reader.feed_eof()

        async def connect(*args, **kwargs):
            return reader, writer

        monkeypatch.setattr(asyncio, "open_connection", connect)
        async with http_request(
            "http://localhost:42/test?q=1", method="POST", body=b"[]"
        ) as response:
            assert await response.body() == b"{}"
        assert writer.closed
        assert b"POST /test?q=1 HTTP/1.1" in writer.data
        assert b"Accept-Encoding: identity" in writer.data
        assert b"Content-Length: 2" in writer.data

    asyncio.run(run())


def raw_transport(kind="ok"):
    @asynccontextmanager
    async def transport(url, **kwargs):
        payload = json.loads(kwargs["body"])
        from minisgl.disagg.control import StartRequest

        StartRequest(
            payload["request_id"],
            0,
            tuple(payload["prompt_token_ids"]),
            payload["max_tokens"],
            payload["ignore_eos"],
        )
        events = []
        for i in range(3 if kind != "short" else 1):
            item = {
                "request_id": payload["request_id"],
                "index": i,
                "token_id": i + 100,
                "finished": i == 2,
            }
            if kind == "index":
                item["index"] += 1
            events.append(("data: " + json.dumps(item) + "\n\n").encode())
        if kind == "late":
            events.append(b'data: {"error":"late retirement failure"}\n\n')
        if kind == "timings":
            events.append(b'data: {"pd_timings":{"t_p_prefill":0.1,"t_proxy_d_queue":0.2}}\n\n')
        if kind != "eof":
            events.append(b"data: [DONE]\n\n")
        yield Reply(events)

    return transport


def test_timing_event_is_recorded_without_counting_an_extra_token():
    result = asyncio.run(
        measure(
            "http://mock",
            Job("timings", [1, 2], 3),
            group="b",
            experiment="e1",
            level="4",
            phase="measure",
            origin=0,
            transport=raw_transport("timings"),
        )
    )
    assert result["ok"] and result["output_tokens"] == 3
    assert result["t_p_prefill"] == 0.1 and result["t_proxy_d_queue"] == 0.2


@pytest.mark.parametrize("group", ["a", "b"])
def test_measured_request_ids_pass_the_real_pd_protocol(group):
    from minisgl.disagg.protocol import check_transfer_id

    result = asyncio.run(
        measure(
            "http://mock",
            Job("protocol-contract", [1, 2], 3),
            group=group,
            experiment="e0",
            level="greedy",
            phase="gate",
            origin=0,
            transport=raw_transport(),
        )
    )
    assert result["ok"], result.get("error")
    check_transfer_id(result["request_id"])


def test_measure_uses_every_real_id_and_includes_first_decode_gap(monkeypatch):
    import workload_client

    ticks = iter([10, 10.2, 10.5, 10.8, 11])
    monkeypatch.setattr(workload_client.time, "perf_counter", lambda: next(ticks))
    result = asyncio.run(
        measure(
            "http://a",
            Job("x", [1, 2], 3),
            group="a",
            experiment="e1",
            level=4,
            phase="measure",
            origin=10,
            transport=raw_transport(),
        )
    )
    assert result["ok"] and result["token_ids"] == [100, 101, 102]
    assert result["ttft"] == pytest.approx(0.2)
    assert result["itl_list"] == pytest.approx([0.3, 0.3])
    assert result["tpot"] == pytest.approx(0.3) and result["e2e"] == 1


@pytest.mark.parametrize("kind", ["short", "late", "eof", "index"])
def test_measure_preserves_partial_tokens_and_counts_failures(kind):
    result = asyncio.run(
        measure(
            "http://a",
            Job("x", [1], 3),
            group="b",
            experiment="e1",
            level=4,
            phase="measure",
            origin=0,
            transport=raw_transport(kind),
        )
    )
    assert not result["ok"] and result["error"]
    assert len(result["token_ids"]) == {"short": 1, "late": 3, "eof": 3, "index": 0}[kind]


def test_measure_deadline_is_an_error_without_retry():
    calls = []

    @asynccontextmanager
    async def transport(*args, **kwargs):
        calls.append(True)
        await asyncio.sleep(0.1)
        yield Reply()

    result = asyncio.run(
        measure(
            "http://a",
            Job("x", [1], 3),
            group="b",
            experiment="e2",
            level=1,
            phase="measure",
            origin=0,
            timeout=0.001,
            transport=transport,
        )
    )
    assert not result["ok"] and result["error_type"] == "TimeoutError" and calls == [True]
