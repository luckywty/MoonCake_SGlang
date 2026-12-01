"""CPU checks of probe reporting only; these never validate GPU attention."""

import builtins
import importlib.util
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def probe():
    path = Path(__file__).resolve().parents[2] / "tools/pd/probe_flashinfer_recompute_mask.py"
    spec = importlib.util.spec_from_file_location("recompute_mask_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_needs_no_torch_or_flashinfer_import(probe, monkeypatch, capsys):
    original = builtins.__import__

    def without_gpu_imports(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "flashinfer"):
            raise AssertionError("--help must not initialize GPU dependencies")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_gpu_imports)
    with pytest.raises(SystemExit) as result:
        probe.main(["--help"])
    assert result.value.code == 0
    assert "--query-count" in capsys.readouterr().out


def test_api_failure_report_is_preserved_on_repeat(probe, monkeypatch, tmp_path):
    def unavailable(args, report):
        raise RuntimeError("synthetic packed_custom_mask unsupported")

    monkeypatch.setattr(probe, "run_probe", unavailable)
    output = tmp_path / "probe.json"
    assert probe.main(["--output", str(output)]) == 1
    contents = output.read_bytes()
    report = json.loads(contents)
    assert report["status"] == "ERROR"
    assert report["model_loaded"] is False
    assert report["error_type"] == "RuntimeError"
    assert "unsupported" in report["error"]
    assert probe.main(["--output", str(output)]) == 2
    assert output.read_bytes() == contents


def test_nonfinite_numerics_still_produce_valid_failure_json(probe, monkeypatch, tmp_path):
    def nonfinite(args, report):
        report["correctness"] = {
            "nonfinite": probe._comparison(
                torch, torch.tensor([float("nan")]), torch.zeros(1), args.atol, args.rtol
            )
        }
        raise RuntimeError("synthetic nonfinite GPU result")

    monkeypatch.setattr(probe, "run_probe", nonfinite)
    output = tmp_path / "nonfinite.json"
    assert probe.main(["--output", str(output)]) == 1
    text = output.read_text()
    assert "NaN" not in text and "Infinity" not in text
    report = json.loads(text)
    assert report["status"] == "ERROR"
    assert not report["correctness"]["nonfinite"]["passed"]
    assert not report["correctness"]["nonfinite"]["finite"]
