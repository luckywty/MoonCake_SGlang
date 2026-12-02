"""P4 GPU probe control/qualification tests run entirely on CPU."""

import builtins
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def probe():
    path = Path(__file__).resolve().parents[2] / "tools/pd/verify_recompute_batch_gpu.py"
    spec = importlib.util.spec_from_file_location("recompute_batch_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(request_id, sequence=1, batch_size=2):
    return {"request_id": request_id, "completed": True,
            "descriptor": {"version": 2, "cache_policy": "REQUEST_ONLY", "diagnostics": {
                "metrics": {"relocated_matches": 1, "batch_size": batch_size,
                            "batch_sequence": sequence}}}}


def test_help_needs_no_gpu_import_or_workers(probe, monkeypatch, capsys):
    original = builtins.__import__

    def cpu_only(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "flashinfer"):
            raise AssertionError("help imported a GPU package")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", cpu_only)
    with pytest.raises(SystemExit) as exc:
        probe.main(["--help"])
    assert exc.value.code == 0
    assert "--concurrency" in capsys.readouterr().out


def test_workload_has_distinct_sources_and_original_positions(probe):
    first = probe.workload(1024, 123, 3)
    assert first == probe.workload(1024, 123, 3)
    assert len({source for source, _ in first}) == 3
    assert [len(target) for _, target in first] == [277, 293, 309]
    for i, (source, target) in enumerate(first):
        start = (i + 1) * 16
        assert len(source) == 256 and target[start:start + 256] == source
        assert all(type(t) is int and 0 <= t < 1024 for t in target)
    with pytest.raises(ValueError):
        probe.workload(2, 123, 2)


@pytest.mark.parametrize("records", [
    [record("a", batch_size=1), record("b", batch_size=1)],
    [record("a", sequence=1), record("b", sequence=2)],
    [record("a"), record("a")],
    [record("a", sequence=True), record("b", sequence=True)],
])
def test_client_concurrency_or_separate_sequences_cannot_prove_batching(probe, records):
    with pytest.raises(ValueError):
        probe.require_batch_evidence(records)


def test_actual_same_worker_batch_is_required_and_reported(probe):
    rows = [record("a", sequence=7), record("b", sequence=7)]
    evidence = probe.require_batch_evidence(rows)
    assert evidence[0]["batch_sequence"] == 7
    assert evidence[0]["batch_size"] == 2
    assert evidence[0]["request_ids"] == ["a", "b"]
    rows[0]["descriptor"]["version"] = 1
    with pytest.raises(ValueError, match="v2"):
        probe.require_batch_evidence(rows)


def test_cpu_worker_rejected_before_any_inference(probe, monkeypatch, tmp_path):
    monkeypatch.setattr(probe, "rpc", lambda *args: {"device": {"type": "cpu"}})
    output = tmp_path / "cpu.json"
    assert probe.main(["--prefill", "localhost:4001", "--decode", "localhost:4002",
                       "--output", str(output)]) == 1
    data = json.loads(output.read_text())
    assert data["status"] == "ERROR" and "CUDA" in data["error"]
    assert data["quality_gate"] == data["performance_gate"] == "UNASSESSED"
    assert "requests" not in data


def test_failure_report_and_no_overwrite(probe, monkeypatch, tmp_path):
    def fail(args, report):
        raise ValueError("actual multi-request batch was not observed")

    monkeypatch.setattr(probe, "run_smoke", fail)
    output = tmp_path / "report.json"
    argv = ["--prefill", "localhost:4001", "--decode", "localhost:4002",
            "--output", str(output)]
    assert probe.main(argv) == 1
    saved = output.read_bytes()
    assert json.loads(saved)["status"] == "ERROR"
    assert probe.main(argv) == 2 and output.read_bytes() == saved


@pytest.mark.parametrize("r1_equal", [True, False])
def test_probe_driver_checks_actual_batches_and_compares_each_baseline(
    probe, monkeypatch, tmp_path, r1_equal,
):
    from minisgl.disagg.pool_handoff_protocol import HandoffCapabilities
    from minisgl.disagg import shared_dram_routing

    capability = HandoffCapabilities.for_recompute(True).to_object()
    p = {"role": "prefill", "status": "ready", "transfer_mode": "shared_pool_handoff",
         "layout": {}, "instance_id": "p-instance", "vocab_size": 1024,
         "handoff_capabilities": capability, "device": {"type": "cuda", "uuid": "GPU-p"},
         "recompute_batch_limits": {"max_batch_size": 2, "batch_tokens": 1024}}
    d = {**p, "role": "decode", "instance_id": "d-instance",
         "device": {"type": "cuda", "uuid": "GPU-d"},
         "decode_observation": {"version": 1, "batch_count": 2, "max_batch_rows": 2}}

    def rpc(endpoint, message, timeout):
        if message["op"] == "decode_observation_reset":
            return {"status": "decode_observation_reset"}
        if message["op"] == "capabilities":
            return {"handoff_capabilities": capability}
        return p if endpoint == "localhost:4001" else d

    def request(args, prompt, count, p_health, p_caps, d_caps, policy, records, case_id, phase):
        row = record(f"{phase}-{case_id}", sequence=1 if phase == "r1" else 2)
        row.update(phase=phase, case_id=case_id, prompt_ids=list(prompt),
                   policy=policy.to_object() if policy else None,
                   requested_tokens=count, output_ids=[case_id] * count)
        if phase == "r1" and case_id == 0 and not r1_equal:
            row["output_ids"][0] = 99
        records.append(row)
        return row

    monkeypatch.setattr(probe, "rpc", rpc)
    monkeypatch.setattr(probe, "_request", request)
    monkeypatch.setattr(shared_dram_routing, "compatible_history", lambda *a: True)
    output = tmp_path / "report.json"
    status = probe.main(["--prefill", "localhost:4001", "--decode", "localhost:4002",
                         "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["status"] == ("GPU_BATCH_SMOKE_PASS" if r1_equal else "ERROR")
    assert status == (0 if r1_equal else 1)
    assert report["planned_requests"] == len(report["requests"]) == 8
    assert set(report["decode_observations"]) == {"r1", "approximate"}
    assert set(report["batch_evidence"]) == {"r1", "approximate"}
    assert report["r1_greedy_equal"] == [r1_equal, True]
    assert sorted(row["policy"]["ratio"] for row in report["requests"]
                  if row["phase"] == "approximate") == [0.15, 0.3]
    assert report["quality_gate"] == report["performance_gate"] == "UNASSESSED"
