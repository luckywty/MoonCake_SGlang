"""Exercise pinned upstream completion logic with CPU tensors and fake forwards."""

import ast
import asyncio
import subprocess
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
from common import OFFICIAL_SHA, PROJECT
from token_server import NativeUnified


@pytest.fixture(scope="module")
def upstream():
    def read(path):
        return subprocess.check_output(
            ["git", "show", f"{OFFICIAL_SHA}:python/minisgl/{path}"], cwd=PROJECT, text=True
        )

    # Use the real pinned Req and scheduler methods; no Engine/CUDA imports or patches.
    core = ModuleType("bench_ab_official_completion_core")
    sys.modules[core.__name__] = core
    try:
        exec(compile(read("core.py"), "official/core.py", "exec"), core.__dict__)
        scheduler = next(
            n
            for n in ast.parse(read("scheduler/scheduler.py")).body
            if isinstance(n, ast.ClassDef) and n.name == "Scheduler"
        )
        methods = {"_process_last_data", "overlap_loop", "normal_loop"}
        body = ast.parse("from __future__ import annotations").body + [
            n for n in scheduler.body if isinstance(n, ast.FunctionDef) and n.name in methods
        ]
        from minisgl.message import DetokenizeMsg

        scope = {
            "ChunkedReq": type("ChunkedReq", (core.Req,), {}),
            "DetokenizeMsg": DetokenizeMsg,
        }
        exec(
            compile(ast.Module(body=body, type_ignores=[]), "official/scheduler.py", "exec"),
            scope,
        )
        yield core, scope
    finally:
        sys.modules.pop(core.__name__, None)


def upstream_replies(upstream, count, overlap):
    core, methods = upstream
    torch = core.torch
    req = core.Req(
        input_ids=torch.tensor([1, 2], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=count,
        uid=0,
        sampling_params=core.SamplingParams(max_tokens=count, ignore_eos=True),
        cache_handle=None,
    )
    replies, forwards, frees = [], [], []

    def schedule():
        if not req.can_decode:
            return None
        batch = core.Batch([req], "prefill" if not forwards else "decode")
        return SimpleNamespace(batch=batch)

    def forward(_):
        # Engine.forward_batch completes one device step before host result processing.
        req.complete_one()
        token = 151645 if not forwards else 100 + len(forwards)
        forwards.append(token)
        return None, torch.tensor([token]), SimpleNamespace(synchronize=lambda: None)

    scheduler = SimpleNamespace(
        engine_stream_ctx=nullcontext(),
        engine=SimpleNamespace(stream=SimpleNamespace(wait_stream=lambda _: None)),
        stream=object(),
        receive_msg=lambda **kwargs: [],
        prefill_manager=SimpleNamespace(runnable=False),
        decode_manager=SimpleNamespace(runnable=True, remove_req=lambda _: None),
        cache_manager=SimpleNamespace(lazy_free_region=nullcontext, cache_req=lambda *a, **k: None),
        finished_reqs=set(),
        eos_token_id=151645,
        send_result=replies.extend,
        _schedule_next_batch=schedule,
        _forward=forward,
        _free_req_resources=lambda _: frees.append(req.uid),
    )
    scheduler._process_last_data = lambda data: methods["_process_last_data"](scheduler, data)
    previous = None
    for _ in range(count + 1):
        if overlap:
            previous = methods["overlap_loop"](scheduler, previous)
        else:
            methods["normal_loop"](scheduler)
    assert len(forwards) == count and len(replies) == count and frees == [0]
    assert not torch.cuda.is_initialized()
    return replies, forwards


@pytest.mark.parametrize("count", [1, 2, 8, 16, 128, 512])
@pytest.mark.parametrize("overlap", [False, True])
def test_adapter_collects_every_id_from_pinned_completion_logic(
    upstream, monkeypatch, count, overlap
):
    from minisgl.env import ENV
    from minisgl.message import AbortBackendMsg, BatchTokenizerMsg, UserMsg

    monkeypatch.setattr(ENV, "DISABLE_OVERLAP_SCHEDULING", not overlap)
    replies, expected = upstream_replies(upstream, count, overlap)
    finished_at = [i + 1 for i, reply in enumerate(replies) if reply.finished]
    assert finished_at == (sorted({max(1, count - 1), count}) if overlap else [count])

    async def run():
        incoming, sent = asyncio.Queue(), []

        class Send:
            async def put(self, message):
                sent.append(message)
                if isinstance(message, UserMsg):
                    assert message.sampling_params.max_tokens == count
                    assert message.sampling_params.ignore_eos
                    await incoming.put(BatchTokenizerMsg(replies))

        backend = NativeUnified(SimpleNamespace(timeout=0.5))
        backend.send, backend.recv = Send(), SimpleNamespace(get=incoming.get)
        backend.process = SimpleNamespace(is_alive=lambda: True)
        listener = asyncio.create_task(backend.listen())
        try:
            actual = [token async for token in backend.stream([1, 2], count, "pinned-request")]
            assert actual == expected  # Includes EOS; no max_tokens inflation or extra forwards.
            assert not backend.pending
            assert not any(isinstance(m, AbortBackendMsg) for m in sent)
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize(
    "overlap,count,messages,error",
    [
        (True, 2, [(10, True)], asyncio.TimeoutError),
        (False, 2, [(10, True)], ValueError),
        (True, 2, [(10, True), (20, False)], ValueError),
        (True, 4, [(10, True)], ValueError),
    ],
)
def test_completion_workaround_still_rejects_missing_ids_and_invalid_flags(
    monkeypatch, overlap, count, messages, error
):
    from minisgl.env import ENV
    from minisgl.message import AbortBackendMsg, BatchTokenizerMsg, DetokenizeMsg, UserMsg

    monkeypatch.setattr(ENV, "DISABLE_OVERLAP_SCHEDULING", not overlap)

    async def run():
        incoming, sent = asyncio.Queue(), []

        class Send:
            async def put(self, message):
                sent.append(message)
                if isinstance(message, UserMsg):
                    await incoming.put(
                        BatchTokenizerMsg(
                            [DetokenizeMsg(0, token, flag) for token, flag in messages]
                        )
                    )

        backend = NativeUnified(SimpleNamespace(timeout=0.02))
        backend.send, backend.recv = Send(), SimpleNamespace(get=incoming.get)
        backend.process = SimpleNamespace(is_alive=lambda: True)
        listener = asyncio.create_task(backend.listen())
        try:
            with pytest.raises(error):
                _ = [token async for token in backend.stream([1, 2], count, "bad-completion")]
            assert not backend.pending
            assert isinstance(sent[-1], AbortBackendMsg)
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    asyncio.run(run())
