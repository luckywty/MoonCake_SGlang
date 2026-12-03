"""CPU process fakes verify fresh service lifecycle and preserved failure logs."""

import json
from types import SimpleNamespace

import pytest

from tools.pd.bench_recompute import run_length_coverage as suite


@pytest.mark.parametrize("failure", [None, "frontend", "client"])
def test_services_start_ready_then_stop_frontend_before_workers(tmp_path, monkeypatch, failure):
    events, processes = [], []
    args = SimpleNamespace(base_control_port=30001, port=18080, startup_timeout=2,
                           request_timeout=2, shutdown_timeout=2)
    job = {"job_id": "cell-b-repeat0", "group": "b", "directory": str(tmp_path / "job"),
           "formal_requests": 16, "commands": {k: [k] for k in ("workers", "frontend", "client")}}

    def spawn(command, **kwargs):
        kind = command[0]
        events.append("start " + kind)
        assert kwargs["start_new_session"] is True
        if kind == failure:
            raise RuntimeError("injected startup failure")
        process = SimpleNamespace(kind=kind, returncode=None)

        def wait(**kwargs):
            process.returncode = 0

        process.wait = wait
        processes.append(process)
        return process

    monkeypatch.setattr(suite, "wait_ready", lambda *a: events.append("ready") or {"status": "ready"})
    monkeypatch.setattr(suite, "stop_owned", lambda process, timeout: events.append("stop " + process.kind))
    result = suite.execute_job(args, job, start_process=spawn)
    assert result["status"] == ("COMPLETE" if failure is None else "ERROR")
    assert [e for e in events if e.startswith("stop ")] == ["stop " + p.kind for p in reversed(processes)]
    assert events.index("ready") < events.index("start frontend")
    assert json.loads((tmp_path / "job/job.json").read_text())["status"] == result["status"]
    assert (tmp_path / "job/workers.log").is_file()


def test_cleanup_failure_is_archived_and_stops_suite_progress(tmp_path, monkeypatch):
    args = SimpleNamespace(port=18080, startup_timeout=1, request_timeout=1, shutdown_timeout=1)
    job = {"job_id": "cell-a-repeat0", "group": "a", "directory": str(tmp_path / "job"),
           "formal_requests": 8, "commands": {"workers": ["worker"], "client": ["client"]}}
    process = SimpleNamespace(returncode=0, wait=lambda **kw: None)
    monkeypatch.setattr(suite, "wait_ready", lambda *a: {"status": "ready"})

    def fail(*args):
        raise RuntimeError("injected cleanup failure")

    monkeypatch.setattr(suite, "stop_owned", fail)
    with pytest.raises(RuntimeError, match="remaining jobs"):
        suite.execute_job(args, job, start_process=lambda *a, **kw: process)
    saved = json.loads((tmp_path / "job/job.json").read_text())
    assert saved["cleanup_errors"] and saved["status"] == "ERROR"


def test_copy_payload_counts_follow_valid_tokens_and_gpu_numa_node():
    from minisgl.disagg.pool_handoff_copy import copy_payload_accounting

    items = [(SimpleNamespace(numa_id=0), 0, 16), (SimpleNamespace(numa_id=5), 16, 3)]
    counts = copy_payload_accounting(items, 144 * 1024, 0)
    assert counts == {"payload_bytes": 19 * 144 * 1024,
                      "local_payload_bytes": 16 * 144 * 1024, "remote_payload_bytes": 3 * 144 * 1024}


def test_stop_owned_still_signals_children_when_leader_exited(monkeypatch):
    calls = []
    process = SimpleNamespace(pid=12345, poll=lambda: 0, wait=lambda **kw: None)

    def killpg(pid, sig):
        calls.append((pid, sig))
        if sig == 0:
            raise ProcessLookupError()

    monkeypatch.setattr(suite.os, "killpg", killpg)
    suite.stop_owned(process, 1)
    assert calls[0] == (12345, suite.signal.SIGINT)


def test_zombie_only_group_does_not_block_next_fresh_job(monkeypatch):
    calls = []
    process = SimpleNamespace(pid=12345, poll=lambda: 0, wait=lambda **kw: None)
    monkeypatch.setattr(suite.os, "killpg", lambda pid, sig: calls.append(sig))
    monkeypatch.setattr(suite, "group_has_live_process", lambda pgid: False)
    suite.stop_owned(process, 1)
    assert calls == [suite.signal.SIGINT, 0]
