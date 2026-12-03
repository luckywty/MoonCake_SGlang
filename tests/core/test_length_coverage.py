"""Frozen synthetic experiment geometry, pairing and plans; no GPU execution."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from tools.pd.bench_recompute.length_coverage import (
    RESOURCES, digest, identity, load_cell, load_manifest, make_bundle, validate_history, write_bundle,
)
from tools.pd.bench_recompute.run_length_coverage import build_parser, build_plan, main
from tools.pd.bench_recompute.system_report import summarize
from tools.pd.bench_recompute.system_workload import load_system_cases


class Tokenizer:
    all_special_ids = [0]

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    manifest, files = make_bundle(Tokenizer())
    return write_bundle(tmp_path_factory.mktemp("lc") / "inputs", manifest, files)


def test_default_grid_fixed_source_and_nested_families(bundle):
    manifest, _ = load_manifest(bundle)
    assert len(manifest["cells"]) == 16
    assert manifest["resources"] == RESOURCES
    for n in (1024, 2048, 4096, 8192):
        family = []
        for fraction in (0, .25, .5, .75):
            _, _, cell, formal, warmup = load_cell(bundle, f"n{n}-h{int(n * fraction)}")
            assert len(formal) == 16 and len(warmup) == 8
            assert all(c.expected_matched_tokens == int(n * fraction) for c in formal + warmup)
            assert len({c.source_token_ids for c in formal + warmup}) == 1
            family.append(formal)
        for i in range(16):
            assert len({cases[i].input_token_ids[:16] for cases in family}) == 1
            for lower, upper in zip(family, family[1:]):
                left, right = lower[i], upper[i]
                end = 16 + right.expected_matched_tokens
                assert left.input_token_ids[end:] == right.input_token_ids[end:]
                assert right.matches[:len(left.matches)] == left.matches
    _, _, longest, _, _ = load_cell(bundle, "n8192-h6144")
    assert longest["retained_kv_upper_bytes"] / 1024**3 == 28.3359375


def test_generation_determinism_and_exact_not_rounded_coverage():
    first, files = make_bundle(Tokenizer(), [1024], ["0", "1/4"], seed=7, targets=2, warmups=1)
    assert (first, files) == make_bundle(Tokenizer(), [1024], [0, ".25"], seed=7, targets=2, warmups=1)
    assert first["source_sha256"] != make_bundle(Tokenizer(), [1024], [0], seed=8, targets=2, warmups=1)[0]["source_sha256"]
    with pytest.raises(ValueError, match="cannot realize exact coverage"):
        make_bundle(Tokenizer(), [512], ["0.25"])
    with pytest.raises(ValueError, match="retained KV"):
        make_bundle(Tokenizer(), targets=32)


def test_new_exact_warmup_cannot_silently_add_coverage(bundle):
    _, _, _, formal, warmup = load_cell(bundle, "n1024-h0")
    changed = list(formal[0].input_token_ids)
    changed[16:272] = warmup[0].input_token_ids[256:512]
    formal[0] = replace(formal[0], input_token_ids=tuple(changed))
    with pytest.raises(ValueError, match="hidden coverage"):
        validate_history(formal, warmup)


def test_manifest_hash_and_source_identity_checked_before_use(bundle, tmp_path):
    manifest = json.loads(bundle.read_text())
    local = tmp_path / "bundle"
    files = {p.name: p.read_bytes() for p in bundle.parent.glob("*.jsonl")}
    copied = write_bundle(local, manifest, files)
    formal = local / manifest["cells"][0]["formal"]["file"]
    formal.write_bytes(formal.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_cell(copied, manifest["cells"][0]["cell_id"])
    modified = deepcopy(manifest)
    modified["resources"]["gpu_pages"] = 2048
    modified["experiment_id"] = identity(modified)
    copied.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="fixed resource"):
        load_manifest(copied)


def plan_args(bundle, output, phase, *extra):
    return build_parser().parse_args(["--manifest", str(bundle), "--model-path", "/readonly/model",
        "--output-dir", str(output), "--phase", phase, *extra])


@pytest.mark.parametrize("phase,jobs,requests", [
    ("pilot", 32, 256), ("r1_gate", 16, 512), ("measure", 96, 1536), ("mechanism", 18, 288),
])
def test_plans_match_design_counts_and_fixed_budgets(bundle, tmp_path, phase, jobs, requests):
    plan = build_plan(plan_args(bundle, tmp_path / "result", phase))
    assert len(plan["jobs"]) == jobs and plan["formal_requests"] == requests
    assert plan["mode"] == "PLAN_ONLY"
    for job in plan["jobs"]:
        args = job["commands"]["workers"]
        assert "9216" in args and "8192" in args
        if job["group"] == "b":
            assert "--pd-enable-selective-recompute" in args
            assert args[args.index("--num-pages") + 1] == "1024"
            assert args[args.index("--pd-recompute-workspace-mib") + 1] == "512"
        else:
            assert args[0] != "taskset"  # A must see the frontend CPUs during preflight.
        assert "--allow-warm-cache" not in job["commands"]["client"]
    if phase == "measure":
        first = plan["jobs"][:6]
        assert [(j["repeat"], j["group"]) for j in first] == [(0, "a"), (0, "b"), (1, "b"), (1, "a"), (2, "a"), (2, "b")]


def test_plan_only_never_probes_gpu_or_starts_services(bundle, tmp_path, monkeypatch):
    from tools.pd.bench_recompute import run_length_coverage as suite

    def forbidden(*args, **kwargs):
        pytest.fail("plan-only must not start/probe GPU services")

    monkeypatch.setattr(suite, "preflight", forbidden)
    monkeypatch.setattr(suite, "execute_job", forbidden)
    output = tmp_path / "plan"
    assert main(["--manifest", str(bundle), "--model-path", "/readonly/model", "--output-dir", str(output),
                 "--phase", "pilot", "--cells", "n1024-h256"]) == 0
    assert len(json.loads((output / "plan.json").read_text())["jobs"]) == 2


def test_cross_cell_pairing_does_not_collide_and_does_not_mix_pilot():
    from test_recompute_system_report import record

    rows = []
    for phase in ("pilot", "measure"):
        for cell in ("n1024-h256", "n2048-h512"):
            for group in ("a", "b"):
                r = record(group)
                r.update(cell_id=cell, experiment_id="lc-frozen", experiment_phase=phase)
                rows.append(r)
    result = summarize(rows)
    assert len(result["comparisons"]) == 4
    assert all(r["paired_attempts"] == 1 for r in result["comparisons"])
    with pytest.raises(ValueError, match="duplicate group/job"):
        summarize([*rows, deepcopy(rows[0])])


def test_loader_keeps_strict_existing_cohorts(bundle):
    manifest, _ = load_manifest(bundle)
    path = bundle.parent / manifest["cells"][1]["formal"]["file"]
    cases = load_system_cases(path)
    assert all(c.cohort == "nonprefix" for c in cases)
    assert digest(path.read_bytes()) == manifest["cells"][1]["formal"]["sha256"]


def test_generated_a_commands_use_real_server_runner_parser(bundle, tmp_path, monkeypatch):
    import argparse
    from pathlib import Path

    # The existing server_runner remains a script-style entry with `from common`.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/pd/bench_ab"))
    from tools.pd.bench_ab import server_runner

    plan = build_plan(plan_args(bundle, tmp_path / "out", "pilot", "--cells", "n1024-h256"))
    command = plan["jobs"][0]["commands"]["workers"]
    parser = argparse.ArgumentParser()
    server_runner.add_arguments(parser)
    parser.add_argument("--group")
    parser.add_argument("--profile")
    parser.add_argument("--output-dir")
    parsed = parser.parse_args(command[2:])
    config = server_runner.Config.from_args(parsed)
    assert config.e1_hbm_gib == 2.25 and config.max_prefill_length == 8192
    assert config.max_seq_len == 9216 and config.max_running_requests == 16


def test_execute_without_gate_keeps_all_jobs_unrun(bundle, tmp_path, monkeypatch):
    from tools.pd.bench_recompute import run_length_coverage as suite

    def forbidden(*args):
        pytest.fail("missing r1 evidence must fail before hardware/service access")

    monkeypatch.setattr(suite, "preflight", forbidden)
    monkeypatch.setattr(suite, "execute_job", forbidden)
    output = tmp_path / "blocked"
    assert main(["--manifest", str(bundle), "--model-path", "/readonly/model", "--output-dir", str(output),
                 "--phase", "measure", "--cells", "n1024-h256", "--execute"]) == 1
    report = json.loads((output / "suite-report.json").read_text())
    assert report["status"] == "ERROR" and len(report["not_run_jobs"]) == 6
    assert not report["jobs"]
