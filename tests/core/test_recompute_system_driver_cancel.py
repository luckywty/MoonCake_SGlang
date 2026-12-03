"""Cancellation drains issued HTTP streams and retains every planned failure."""

import asyncio
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace

import pytest
from tools.pd.bench_recompute import run_system as driver
from test_recompute_system_driver import FakeHTTP, args_for


class BlockingTargets(FakeHTTP):
    def __init__(self):
        super().__init__()
        self.partial = asyncio.Event()
        self.release = asyncio.Event()
        self.opened = self.closed = 0

    @asynccontextmanager
    async def transport(self, url, *, body, **kwargs):
        raw = json.loads(body)
        if url.endswith("/observations/reset") or raw.get("recompute_policy") is None:
            async with super().transport(url, body=body, **kwargs) as response:
                yield response
            return
        self.requests.append(raw)
        self.opened += 1

        async def chunks():
            frame = {"request_id": raw["request_id"], "index": 0, "token_id": 11,
                     "finished": False}
            yield ("data: " + json.dumps(frame) + "\n\n").encode()
            # This resumes only after the client has retained its first token.
            if self.opened >= 2:
                self.partial.set()
            await self.release.wait()

        try:
            yield SimpleNamespace(status=200, chunks=chunks)
        finally:
            self.closed += 1


@pytest.mark.parametrize("kind", ["closed_loop", "poisson"])
def test_cancelled_run_drains_http_and_keeps_partial_and_unissued_denominator(tmp_path, monkeypatch, kind):
    args = args_for(tmp_path, "--load-kind", kind, "--seconds", "1", "--allow-repeat-targets")
    schedule = ([(None, 1)] * 4 if kind == "closed_loop"
                else [(0.0, 1), (0.01, 1), (0.5, 0), (0.75, 0)])
    monkeypatch.setattr(driver, "make_schedule", lambda *args: schedule)

    async def run():
        fake = BlockingTargets()
        task = asyncio.create_task(driver.run_experiment(args, transport=fake.transport, fetch=fake.fetch))
        await asyncio.wait_for(fake.partial.wait(), 3)
        task.cancel()
        report = await asyncio.wait_for(task, 3)
        assert report["status"] == "CANCELLED"
        assert fake.opened == fake.closed == 2
        path = args.output_dir / "samples.jsonl"
        snapshot = path.read_bytes()
        rows = [json.loads(line) for line in snapshot.decode().splitlines()]
        measured = [r for r in rows if r["phase"] == "measure"]
        assert len(measured) == 4 and not any(r["ok"] for r in measured)
        issued = [r for r in measured if r.get("dispatch_state") != "not_dispatched"]
        pending = [r for r in measured if r.get("dispatch_state") == "not_dispatched"]
        assert len(issued) == len(pending) == 2
        assert all(r["token_ids"] == [11] and r["error_type"] == "CancelledError" for r in issued)
        assert all(r["token_ids"] == [] and r["error_type"] == "CancelledBeforeDispatch" for r in pending)
        assert {r["job_id"] for r in measured} == {f"job-{i}" for i in range(4)}
        assert report["window"]["planned_requests"] == 4 and report["window"]["interrupted"]
        await asyncio.sleep(0.02)
        assert path.read_bytes() == snapshot and fake.opened == 2
        assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]

    asyncio.run(run())


def test_a_preflight_rejects_active_workers_and_records_unverifiable_cache_precondition(tmp_path):
    from tools.pd.bench_ab.common import OFFICIAL_SHA

    args = args_for(tmp_path)
    args.group = "a"
    worker = {"group": "a", "source_sha": OFFICIAL_SHA, "tp_size": 1, "cuda_graph": False,
              "overlap_scheduling": False, "active_requests": 1}
    state = {"status": "ready", "protocol": "bench-token-v1", "policy": "least-inflight",
             "backends": [worker, dict(worker, active_requests=0)]}
    with pytest.raises(ValueError, match="idle"):
        driver.validate_health(state, args)

    async def failed_preflight(url, **kwargs):
        return state

    report = asyncio.run(driver.run_experiment(args, fetch=failed_preflight))
    assert report["status"] == "ERROR"
    config = json.loads((args.output_dir / "run.json").read_text())
    assert "cannot verify" in config["external_precondition"]
