"""GPU smoke reporting/control validation only; these are CPU tests."""

import builtins
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def probe():
    path = Path(__file__).resolve().parents[2] / "tools/pd/verify_recompute_handoff_gpu.py"
    spec = importlib.util.spec_from_file_location("recompute_handoff_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_requires_no_gpu_import_or_server(probe, monkeypatch, capsys):
    original = builtins.__import__

    def import_cpu_only(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "flashinfer"):
            raise AssertionError("help must be available without GPU imports")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_cpu_only)
    with pytest.raises(SystemExit) as exc:
        probe.main(["--help"])
    assert exc.value.code == 0
    assert "--prefill" in capsys.readouterr().out


def test_fixed_raw_tokens_are_deterministic_valid_and_page_shifted(probe):
    first = probe.workload(1024, 123)
    assert first == probe.workload(1024, 123)
    source, target = first
    assert len(source) == 256 and len(target) == 277
    assert target[16:272] == source
    assert all(type(t) is int and 0 <= t < 1024 for t in target)
    with pytest.raises(ValueError):
        probe.workload(2, 123)


def test_cpu_or_unverifiable_device_cannot_be_called_gpu_validation(probe):
    peer = {"device": {"type": "cpu", "uuid": None}}
    with pytest.raises(ValueError, match="CUDA"):
        probe.validate_devices(peer, peer)
    gpu = {"device": {"type": "cuda", "uuid": "GPU-a"}}
    with pytest.raises(ValueError, match="distinct"):
        probe.validate_devices(gpu, gpu)
    with pytest.raises(ValueError, match="UUID"):
        probe.validate_devices(gpu, {"device": {"type": "cuda", "uuid": None}})
    probe.validate_devices(gpu, {"device": {"type": "cuda", "uuid": "GPU-b"}})


def test_fallback_cannot_pass_actual_v2_check(probe):
    with pytest.raises(ValueError, match="v2"):
        probe.require_actual_recompute({"version": 1})
    with pytest.raises(ValueError, match="REQUEST_ONLY"):
        probe.require_actual_recompute({"version": 2, "cache_policy": "EXACT"})
    with pytest.raises(ValueError, match="relocated"):
        probe.require_actual_recompute({"version": 2, "cache_policy": "REQUEST_ONLY"})
    probe.require_actual_recompute({"version": 2, "cache_policy": "REQUEST_ONLY",
                                    "diagnostics": {"metrics": {"relocated_matches": 1}}})


def test_real_smoke_control_flow_rejects_cpu_before_inference(probe, monkeypatch, tmp_path):
    monkeypatch.setattr(probe, "rpc", lambda *a: {"device": {"type": "cpu"}})
    output = tmp_path / "cpu.json"
    assert probe.main(["--prefill", "localhost:4001", "--decode", "localhost:4002",
                       "--output", str(output)]) == 1
    data = json.loads(output.read_text())
    assert data["status"] == "ERROR" and "CUDA" in data["error"]
    assert "requests" not in data


def test_failure_is_reported_and_existing_report_is_preserved(probe, monkeypatch, tmp_path):
    def cpu_failure(args, report):
        raise ValueError("P/D workers must use CUDA")

    monkeypatch.setattr(probe, "run_smoke", cpu_failure)
    path = tmp_path / "report.json"
    argv = ["--prefill", "localhost:4001", "--decode", "localhost:4002", "--output", str(path)]
    assert probe.main(argv) == 1
    saved = path.read_bytes()
    data = json.loads(saved)
    assert data["status"] == "ERROR" and data["quality_gate"] == "UNASSESSED"
    assert "CUDA" in data["error"]
    assert probe.main(argv) == 2 and path.read_bytes() == saved
