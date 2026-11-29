import argparse
import asyncio
import json
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from common import OFFICIAL_SHA
from token_server import NativeUnified, RoutedPD


def test_native_message_adapter_keeps_eos_ids_and_aborts_only_its_own_request():
    from minisgl.message import AbortBackendMsg, BatchTokenizerMsg, DetokenizeMsg, UserMsg

    async def run(cancel):
        replies, sent = asyncio.Queue(), []

        class Send:
            async def put(self, message):
                sent.append(message)
                if isinstance(message, UserMsg):
                    assert message.sampling_params.ignore_eos
                    await replies.put(
                        BatchTokenizerMsg(
                            [
                                DetokenizeMsg(message.uid, 151645, False),
                                DetokenizeMsg(message.uid, 42, True),
                            ]
                        )
                    )

        backend = NativeUnified(SimpleNamespace(timeout=1))
        backend.send, backend.recv = Send(), SimpleNamespace(get=replies.get)
        backend.process = SimpleNamespace(is_alive=lambda: True)
        listener = asyncio.create_task(backend.listen())
        try:
            stream = backend.stream([1, 2], 2, "request")
            assert await stream.__anext__() == 151645  # Never decode/re-tokenize or drop EOS.
            if cancel:
                await stream.aclose()
                assert isinstance(sent[-1], AbortBackendMsg) and sent[-1].uid == 0
            else:
                assert [t async for t in stream] == [42]
                assert len(sent) == 1
            assert not backend.pending
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    asyncio.run(run(False))
    asyncio.run(run(True))


def test_cancelled_hash_request_keeps_capacity_until_running_job_finishes():
    async def run():
        future = Future()
        future.set_running_or_notify_cancel()
        backend = RoutedPD(SimpleNamespace(max_running_requests=1))
        backend.slots = asyncio.BoundedSemaphore(1)
        backend.pool = SimpleNamespace(submit=lambda *args: future)
        backend.spec = SimpleNamespace(manifest="spec")
        stream = backend.stream([1, 2], 2, "request")
        first = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert backend.slots.locked()
        future.set_result("prepared")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not backend.slots.locked()

    asyncio.run(run())


@pytest.mark.parametrize("mismatch", [False, True])
def test_run_all_checks_both_groups_before_performance_and_stops_on_gate_failure(
    monkeypatch, tmp_path, mismatch
):
    import run_all

    calls = []

    class Runner:
        def __init__(self, config, output):
            self.current, self.events, self.geometry = None, [], {"mock": True}
            self.url = "http://mock"

        async def start(self, group, profile):
            self.current = group, profile
            calls.append(("start", group, profile))

        async def stop(self):
            calls.append(("stop",))
            self.current = None

    async def hardware(*args, **kwargs):
        (args[1]).mkdir()
        return {"source_shas": {"a": OFFICIAL_SHA, "b": "current"}, "topology": {"mock": True}}

    async def gate(url, factory, load, group, path, timeout):
        calls.append(("gate", group))
        return [
            {
                "case": str(i),
                "prompt_sha256": str(i),
                "ok": True,
                "token_ids": [i + int(mismatch and group == "b")],
            }
            for i in range(20)
        ]

    async def workload(*args, **kwargs):
        assert ("gate", "a") in calls and ("gate", "b") in calls
        calls.append(("measure", kwargs["group"]))

    monkeypatch.setattr(run_all, "ServerRunner", Runner)
    monkeypatch.setattr(run_all, "hardware_preflight", hardware)
    monkeypatch.setattr(run_all, "collect_gate", gate)
    monkeypatch.setattr(run_all, "load_factory", lambda *args: object())
    monkeypatch.setattr(run_all, "run_e1", workload)
    parser = argparse.ArgumentParser()
    run_all.add_arguments(parser)
    run_all.add_load_arguments(parser)
    parser.add_argument("--groups", default="a,b")
    parser.add_argument("--experiments", default="e0,e1")
    parser.add_argument("--output-dir", type=type(tmp_path))
    output = tmp_path / "result"
    args = parser.parse_args(["--model-path", str(tmp_path / "model"), "--output-dir", str(output)])
    code = asyncio.run(run_all.execute(args))
    state = json.loads((output / "run.json").read_text())
    assert calls[-1] == ("stop",)
    assert (code, state["status"]) == ((1, "FAIL") if mismatch else (0, "COMPLETE"))
    assert sum(c[0] == "measure" for c in calls) == (0 if mismatch else 2)
    assert (output / "report.md").exists()
