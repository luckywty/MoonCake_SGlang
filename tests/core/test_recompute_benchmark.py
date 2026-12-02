"""P1 workload, quality gates and failure evidence; no GPU performance claims."""

from __future__ import annotations

import builtins
import json
from copy import deepcopy
import sys
from types import SimpleNamespace

import pytest
import torch

from tools.pd.bench_recompute import run_single_gpu as driver
from tools.pd.bench_recompute.common import assess_gate, load_cases, load_policy, paired_summary
from tools.pd.bench_recompute.make_workload import make_cases
from tools.pd.bench_recompute.metrics import teacher_metrics


def case_dict():
    source = list(range(512))
    return {"id": "example", "source_token_ids": source,
            "input_token_ids": [2] * 16 + source[256:] + [3] * 240,
            "matches": [{"source_start": 256, "target_start": 16, "length": 256}]}


def write_jsonl(tmp_path, cases):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(c) for c in cases))
    return path


def test_manifest_accepts_page_aligned_nonprefix_mapping(tmp_path):
    cases = load_cases(write_jsonl(tmp_path, [case_dict()]))
    assert cases[0].matches == ((256, 16, 256),)
    assert cases[0].purpose == "synthetic"


@pytest.mark.parametrize(
    "fault", ["offset", "identity", "overlap", "duplicate", "unknown", "label"])
def test_manifest_rejects_invalid_mapping_or_unsupported_contract(tmp_path, fault):
    raw = case_dict()
    cases = [raw]
    if fault == "offset":
        raw["matches"][0]["target_start"] = 17
    elif fault == "identity":
        raw["input_token_ids"][16] = 0
    elif fault == "overlap":
        raw["matches"] *= 2
    elif fault == "duplicate":
        cases.append(deepcopy(raw))
    elif fault == "unknown":
        raw["unrecognized"] = True
    else:
        raw["purpose"] = "quality"
    with pytest.raises(ValueError):
        load_cases(write_jsonl(tmp_path, cases))


def test_generated_controls_keep_token_identity_and_do_not_claim_task_quality(tmp_path):
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return [ord(c) for c in text]
    first = make_cases(Tokenizer(), [512, 1024], 20261129)
    assert first == make_cases(Tokenizer(), [512, 1024], 20261129)
    loaded = load_cases(write_jsonl(tmp_path, first))
    assert len(loaded) == 6
    assert all(c.purpose == "synthetic" and not c.expected_token_ids for c in loaded)
    assert loaded[0].matches == ()
    assert len(loaded[-1].matches) == 3


def policy_dict():
    return {"max_mean_kl": 0.01, "min_teacher_top1_agreement": 0.99,
            "max_task_accuracy_drop": 0.0, "min_exact_task_accuracy": 0.5, "min_quality_cases": 1,
            "required_benefit_case_ids": ["quality"], "min_ttft_reduction_pct": 5.0}


def result_dict():
    pairs = [{"round": r, "exact_ms": 10.0, "selective_ms": 8.0} for r in range(3)]
    return {"id": "quality", "purpose": "quality", "material_unchanged": True,
            "exact_validation": {"passed": True}, "variants": [
                {"ratio": 0.15, "teacher_forcing": {"mean_kl": 0.001, "top1_agreement": 1.0},
                 "task_exact_correct": True, "task_selective_correct": True,
                 "performance": paired_summary(pairs)}]}


def test_no_policy_never_promotes_p1():
    gate = assess_gate([result_dict()], None, "NVIDIA GeForce RTX 4090")
    assert gate["status"] == "UNASSESSED"
    assert not gate["promotion_authorized"]


def test_predeclared_policy_requires_quality_repeated_gain_and_4090(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy_dict()))
    policy = load_policy(path)
    result = result_dict()
    gate = assess_gate([result], policy, "NVIDIA GeForce RTX 4090")
    assert gate["status"] == "CANDIDATE_PASS"
    assert gate["promotion_authorized"] is False
    assert assess_gate([result], policy, "NVIDIA GeForce RTX 5090")["status"] == "FAIL"
    result["purpose"] = "synthetic"
    assert assess_gate([result], policy, "NVIDIA GeForce RTX 4090")["status"] == "FAIL"


@pytest.mark.parametrize("fault", ["task", "teacher", "invariant", "one_slow_round"])
def test_quality_or_benefit_failure_is_not_hidden(fault):
    result = result_dict()
    variant = result["variants"][0]
    if fault == "task":
        variant["task_selective_correct"] = False
    elif fault == "teacher":
        variant["teacher_forcing"]["mean_kl"] = 0.5
    elif fault == "invariant":
        result["material_unchanged"] = False
    else:
        variant["performance"]["round_median_saved_ms"]["1"] = -0.1
    assert assess_gate([result], policy_dict(), "NVIDIA GeForce RTX 4090")["status"] == "FAIL"


def test_logit_metrics_compare_shared_teacher_history_not_absolute_offset():
    logits = [torch.tensor([[1.0, 2.0, 3.0]])]
    metrics = teacher_metrics([logits[0] + 4], logits)
    assert metrics["mean_kl"] == pytest.approx(0, abs=1e-6)
    assert metrics["top1_agreement"] == 1
    assert metrics["max_abs_logit_error"] == 4
    with pytest.raises(ValueError, match="nonfinite"):
        teacher_metrics([torch.full((1, 3), float("nan"))], logits)


@pytest.mark.parametrize("fault", ["no_variants", "missing_ratio", "nan_quality", "nan_gain",
                                 "missing_task_result", "bad_exact_baseline"])
def test_incomplete_or_nonfinite_results_never_pass_the_gate(fault):
    result = result_dict()
    second = deepcopy(result)
    second["id"] = "second"
    if fault == "no_variants":
        result["variants"] = second["variants"] = []
    elif fault == "missing_ratio":
        extra = deepcopy(second["variants"][0])
        extra["ratio"] = 0.3
        second["variants"].append(extra)
    elif fault == "nan_quality":
        result["variants"][0]["teacher_forcing"]["mean_kl"] = float("nan")
    elif fault == "nan_gain":
        result["variants"][0]["performance"]["median_reduction_pct"] = float("nan")
    elif fault == "missing_task_result":
        result["variants"][0]["task_selective_correct"] = None
    else:
        for r in (result, second):
            r["variants"][0]["task_exact_correct"] = False
    gate = assess_gate([result, second], policy_dict(), "NVIDIA GeForce RTX 4090")
    assert gate["status"] == "FAIL" and not gate["promotion_authorized"]


def test_help_does_not_import_gpu_stack(monkeypatch, capsys):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "flashinfer", "transformers"):
            raise AssertionError("help must not import GPU/model dependencies")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(SystemExit) as exc:
        driver.main(["--help"])
    assert exc.value.code == 0
    assert "--enable-recompute" in capsys.readouterr().out


def test_failed_run_writes_error_and_refuses_overwrite(tmp_path, monkeypatch):
    def failed(args, report):
        raise RuntimeError("injected CUDA unavailable")
    monkeypatch.setattr(driver, "run", failed)
    out = tmp_path / "run"
    args = ["--model-path", str(tmp_path), "--workload", str(tmp_path / "unused"),
            "--output-dir", str(out)]
    assert driver.main(args) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "ERROR" and report["model_loaded"] is False
    original = (out / "report.json").read_bytes()
    assert driver.main(args) == 2
    assert (out / "report.json").read_bytes() == original


def test_offline_feature_remains_explicit_opt_in(tmp_path):
    args = driver.build_parser().parse_args([
        "--model-path", str(tmp_path), "--workload", "unused", "--output-dir", "unused"])
    with pytest.raises(ValueError, match="disabled by default"):
        driver._validate_args(args)


def test_driver_rebuilds_exact_cache_after_r1_before_baseline_continuation(tmp_path, monkeypatch):
    """Exercise the real benchmark loop with explicit fake device ownership.

    r=1 deliberately leaves a distinguishable pool identity. Using an older
    logits tensor without a new accurate Prompt must fail on its first suffix.
    This checks orchestration, not GPU numerics or performance.
    """
    import minisgl.recompute.executor as executor_module
    import minisgl.recompute.runtime as runtime_module
    from minisgl.recompute.executor import ExecutionResult
    from minisgl.recompute.types import LayerKV, RequestCachePolicy

    class Runtime:
        def __init__(self, *args, **kwargs):
            self.model = self
            self.ctx = SimpleNamespace()
            self.device = torch.device("cpu")
            self.model_config = SimpleNamespace(num_layers=3, vocab_size=1024)
            self.diagnostics = {"cpu_control_flow_fixture": True}
            self.state = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def make_batch(self, ids, cached_len=0):
            return SimpleNamespace(ids=ids, cached_len=cached_len)

        def snapshot_kv(self, length):
            return tuple(LayerKV(torch.zeros(length, 1, 2), torch.zeros(length, 1, 2))
                         for _ in range(3))

        def restore_material(self, material, mappings):
            return {"copied_bytes": 0, "cpu_control_flow_fixture": True}

    class Executor:
        def __init__(self, model, ctx, config):
            self.runtime = model

        def result(self, batch, capture, policy):
            return ExecutionResult(torch.tensor([[2.0, 1.0]]),
                torch.arange(len(batch.ids)), policy,
                self.runtime.snapshot_kv(len(batch.ids)) if capture else None, {})

        def full_forward(self, batch, capture_kv=False):
            if batch.cached_len:
                assert self.runtime.state != "r1", "baseline suffix inherited r=1 KV"
            else:
                self.runtime.state = "exact"
            return self.result(batch, capture_kv, RequestCachePolicy.EXACT)

        def forward(self, batch, plan, capture_kv=False):
            self.runtime.state = "r1" if plan.ratio == 1 else "fused"
            return self.result(batch, capture_kv, RequestCachePolicy.REQUEST_ONLY)

    monkeypatch.setattr(runtime_module, "OfflineRuntime", Runtime)
    monkeypatch.setattr(executor_module, "SelectiveRecomputeExecutor", Executor)
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__="fixture"))
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    methods = {"is_available": lambda: True, "set_device": lambda *a: None,
        "synchronize": lambda *a: None, "get_device_name": lambda *a: "NVIDIA GeForce RTX 4090",
        "get_device_capability": lambda *a: (8, 9),
        "get_device_properties": lambda *a: SimpleNamespace(total_memory=24 * 1024**3),
        "max_memory_allocated": lambda *a: 0, "max_memory_reserved": lambda *a: 0}
    for name, fn in methods.items():
        monkeypatch.setattr(torch.cuda, name, fn)
    workload = write_jsonl(tmp_path, [case_dict()])
    output = tmp_path / "control-run"
    code = driver.main(["--enable-recompute", "--model-path", str(tmp_path),
        "--workload", str(workload), "--output-dir", str(output), "--ratios", "0.15",
        "--rounds", "1", "--iterations", "1", "--warmup", "1", "--quality-tokens", "2"])
    report = json.loads((output / "report.json").read_text())
    assert code == 0, report
    assert report["status"] == "COMPLETE" and report["gate"]["status"] == "UNASSESSED"
    assert report["complete_pairs"] == 1
    assert report["results"][0]["material_unchanged"] is True
