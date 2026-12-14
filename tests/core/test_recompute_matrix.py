"""Matrix scheduling, CPU fake SSE archives and continuation. No GPU performance claims."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
from test_length_coverage_driver import Tokenizer, run

from tools.pd.bench_recompute import matrix, matrix_report, run_matrix
from tools.pd.bench_recompute.length_coverage import (
    implementation_fingerprint,
    make_bundle,
    write_bundle,
)
from tools.pd.bench_recompute.report_length_coverage import read_runs

CID = "n1024-h512"


def job_list():
    cells = {}
    for cid in matrix.CELLS:
        n, h = (int(s[1:]) for s in cid.split("-"))
        cells[cid] = {"input_tokens": n, "hit_tokens": h, "coverage": h / n}
    return matrix.new_jobs(cells, 20261129)


def test_only_missing_arms_in_frozen_order():
    jobs = job_list()
    assert len({j["output_subdirectory"] for j in jobs}) == 75
    assert [j["cell_id"] for j in jobs[:12]] == list(matrix.CELLS)
    assert all(j["group"] == "b" and j["input_tokens"] <= 4096 for j in jobs)
    assert Counter((j["arm"], j["expected_path"]) for j in jobs) == {
        ("r1", "fallback"): 3,
        ("r1", "pipeline"): 9,
        ("B0", "accurate"): 27,
        ("B2", "fallback"): 9,
        ("B2", "pipeline"): 27,
    }
    assert sum(j["formal_requests"] for j in jobs) == 1008
    assert sum(j["correctness_requests"] for j in jobs) == 384
    assert [matrix.key(j) for j in jobs[12:14]] == [
        ("n4096-h3072", "B2", 0),
        ("n4096-h3072", "B0", 0),
    ]
    for cid in matrix.CELLS:
        previous = None
        for rep in range(3):
            group = [j["arm"] for j in jobs[12:] if j["cell_id"] == cid and j["repeat"] == rep]
            if cid in {"n1024-h0", "n1024-h256", "n1024-h768"}:
                assert group == ["B2"]
            else:
                assert sorted(group) == ["B0", "B2"]
                if rep:
                    assert previous == group[::-1]
                previous = group


@pytest.fixture
def small(tmp_path, monkeypatch):
    # Real run_system writes the client files, using the existing fake SSE server.
    manifest = write_bundle(tmp_path / "inputs", *make_bundle(Tokenizer(), [1024], [".5"]))
    output = tmp_path / "output"
    output.mkdir()
    args = run_matrix.build_parser().parse_args(["--output-dir", str(output), "--execute"])
    args.manifest = manifest
    monkeypatch.setattr(run_matrix, "CELLS", (CID,))
    monkeypatch.setattr(matrix_report, "CELLS", (CID,))
    monkeypatch.setattr(run_matrix, "placement", lambda a: None)
    args.prefill_cpus, args.decode_cpus, args.frontend_cpus = "0", "1", "2"
    old = tmp_path / "serial"
    run(manifest, old, cid=CID)
    (history,) = read_runs([old], manifest)
    jobs = [j for j in job_list() if j["cell_id"] == CID and j["repeat"] == 0]
    plan = {
        "implementation_sha256": implementation_fingerprint()[1],
        "expected_model": {},
        "new_jobs": jobs,
        "reused_runs": [{"cell_id": CID, "arm": "B1", "repeat": 0, "cohort": "retry04"}],
        "case_order_per_cell_repeat": {
            CID + "/repeat0": [r["case_id"] for r in matrix.targets(history)]
        },
    }
    return args, plan, {(CID, "B1", 0): history}


def fake_preflight(args):
    state = {
        "gpus": [
            {
                "uuid": "GPU-fake-" + role,
                "gpu_memory_numa_node": str(i),
                "memory.total": "49140",
                "power.limit": "450",
                "driver_version": "fake",
                "pci.bus_id": str(i),
            }
            for i, role in enumerate(("prefill", "decode"))
        ],
        "cpu_masks": [[0], [1], [2]],
        "versions": {},
        "model_geometry": {},
    }
    matrix_report.write(args.output_dir / "preflight.json", state)
    return state


def fake_execute(args, job, *, pipeline=True):
    service = Path(job["directory"])
    cmd = job["commands"]["client"]
    assert "--pd-recompute-profile" not in job["commands"]["workers"]
    assert cmd[cmd.index("--group") + 1] == "b"
    phase = cmd[cmd.index("--experiment-phase") + 1]
    strategy = cmd[cmd.index("--b-strategy") + 1]
    assert (strategy == "accurate") == (phase == "mechanism")
    report, _ = run(
        args.manifest,
        service / "run",
        cid=CID,
        strategy=strategy,
        phase=phase,
        mode=cmd[cmd.index("--mode") + 1],
    )
    for i, worker in enumerate(report["health_before"]["workers"]):
        worker.update(numa_id=i, recompute_profile_enabled=False)
    matrix_report.write(service / "run/report.json", report)
    raw = service / "run/samples.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    for row in rows:
        if (
            pipeline
            and strategy == "selective"
            and row["phase"] in ("r1_gate", "measure", "warmup")
        ):
            row["metadata"]["diagnostics"]["metrics"].update(
                kv_pipeline_enabled=1, kv_loaded_layers=35, kv_prefetch_depth=1
            )
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = {"job_id": job["job_id"], "status": "COMPLETE"}
    matrix_report.write(service / "job.json", result)
    return result


def test_failed_gate_retry_and_partial_resume(small, monkeypatch):
    args, plan, history = small
    calls = []

    def execute(a, job):
        calls.append(job["job_id"])
        return fake_execute(a, job, pipeline=len(calls) > 1)

    monkeypatch.setattr(run_matrix.driver, "preflight", fake_preflight)
    monkeypatch.setattr(run_matrix.driver, "execute_job", execute)
    with pytest.raises(ValueError, match="35-layer"):
        run_matrix.run_suite(args, plan, history.copy())
    assert len(calls) == 1
    assert list(args.output_dir.glob("r1_gate/*/attempt-001/failure.json"))
    args.max_jobs = 1
    assert run_matrix.run_suite(args, plan, history.copy()) == "PARTIAL"
    assert calls[0] == calls[1]
    args.max_jobs = None
    assert run_matrix.run_suite(args, plan, history.copy()) == "COMPLETE"
    assert len(calls) == 4
    # Recover a run interrupted immediately before its receipt was committed.
    next(args.output_dir.glob("measure/*/attempt-*/accepted.json")).unlink()
    assert run_matrix.run_suite(args, plan, history.copy()) == "COMPLETE"
    assert len(calls) == 4
    assert len(list(args.output_dir.rglob("accepted.json"))) == 3
    report = json.loads((args.output_dir / "summary.json").read_text())
    assert report["completed_gate_runs"] == 1 and report["completed_formal_runs"] == 2
    assert report["output_pairs"] == 16 and report["different_output_pairs"] == 0
    assert [row["scope"] for row in report["comparisons"]] == [
        "HISTORICAL_ONLY",
        "SAME_COHORT",
        "HISTORICAL_ONLY",
    ]
    assert report["comparisons"][0]["ttft_reduction_pct"] is None
    assert report["comparisons"][1]["ttft_reduction_pct"] is not None
    receipt = next(args.output_dir.rglob("accepted.json"))
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="accepted run changed"):
        run_matrix.run_suite(args, plan, history.copy())
    assert len(calls) == 4


def test_wrong_implementation_and_order_are_not_reused(small):
    _, plan, history = small
    item = plan["reused_runs"][0]
    serial = history[matrix.key(item)]
    order = plan["case_order_per_cell_repeat"][CID + "/repeat0"]
    with pytest.raises(ValueError, match="implementation"):
        matrix.audit(serial, item, "wrong", order)
    with pytest.raises(ValueError, match="reordered"):
        matrix.audit(serial, item, plan["implementation_sha256"], order[::-1])
    with pytest.raises(ValueError, match="35-layer"):
        matrix.audit(serial, dict(item, arm="B2"), plan["implementation_sha256"], order)


def test_output_comparison_records_mismatches_and_refuses_wrong_pairs(small):
    _, _, history = small
    serial = history[CID, "B1", 0]
    current = deepcopy(serial)
    row = matrix.targets(current)[0]
    row["token_ids"][9] += 1
    diff = matrix_report.compare_outputs(serial, current)
    assert diff[0]["different_tokens"] == 1 and diff[0]["first_difference_zero_based"] == 9
    row["prompt_sha256"] = "other"
    with pytest.raises(ValueError, match="identity"):
        matrix_report.compare_outputs(serial, current)


def test_hardware_change_cannot_create_same_cohort_comparison(small):
    _, plan, history = small
    for arm in ("B0", "B2"):
        history[CID, arm, 0] = dict(history[CID, "B1", 0], run_id=arm, cohort="node-" + arm)
    report = matrix_report.summarize_matrix(plan, history)
    assert all(p["scope"] == "HISTORICAL_ONLY" for p in report["comparisons"])
    assert all(p["ttft_reduction_pct"] is None for p in report["comparisons"])


def test_history_is_read_only_and_unrecognized_summary_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_matrix.main(["--history-root", str(tmp_path), "--output-dir", str(tmp_path / "new")])
    (tmp_path / "summary-retry05.json").write_text("{}")
    with pytest.raises(ValueError, match="summary SHA"):
        matrix.history(tmp_path, None, "wrong")


def test_changed_model_is_rejected_before_launch(small, monkeypatch):
    args, plan, history = small
    plan["expected_model"] = {"config_sha256": "different"}
    monkeypatch.setattr(run_matrix, "placement", lambda a: None)
    monkeypatch.setattr(run_matrix.driver, "preflight", fake_preflight)
    monkeypatch.setattr(
        run_matrix.driver, "execute_job", lambda *a: pytest.fail("unexpected launch")
    )
    with pytest.raises(ValueError, match="model configuration"):
        run_matrix.run_suite(args, plan, history.copy())


def test_explicit_masks_are_respected_before_automatic_placement(monkeypatch):
    args = run_matrix.build_parser().parse_args(
        ["--output-dir", "/unused", "--decode-cpus", "1-3", "--frontend-cpus", "4,5"]
    )
    monkeypatch.setattr(run_matrix.os, "sched_getaffinity", lambda pid: set(range(16)))
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pattern: [Path("/fake/node0/cpulist"), Path("/fake/node1/cpulist")],
    )
    monkeypatch.setattr(Path, "read_text", lambda self: "0-7" if "node0" in str(self) else "8-15")
    run_matrix.placement(args)
    assert args.decode_cpu_numa_node == 0 and args.prefill_cpu_numa_node == 1
    assert args.prefill_cpus == "8,9,10" and args.decode_cpus == "1,2,3"


def test_local_archive_plan_only_rebuilds_45_runs_without_gpu(tmp_path, monkeypatch):
    history = run_matrix.build_parser().parse_args(["--output-dir", str(tmp_path)]).history_root
    if not (history / "summary-retry05.json").exists():
        pytest.skip("local frozen experiment archive not installed")

    def forbidden(*args, **kwargs):
        pytest.fail("plan-only must not reserve resources or start any workers")

    monkeypatch.setattr(run_matrix.driver, "preflight", forbidden)
    monkeypatch.setattr(run_matrix.driver, "execute_job", forbidden)
    directory = tmp_path / "plan"
    assert run_matrix.main(["--output-dir", str(directory)]) == 0
    plan = json.loads((directory / "plan.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["status"] == "PLAN_ONLY"
    assert len(plan["case_order_per_cell_repeat"]) == 36
    assert Counter((r["arm"], r["cohort"]) for r in summary["runs"]) == {
        ("B1", "retry04"): 27,
        ("B1", "retry05"): 9,
        ("B0", "retry05"): 9,
    }
    assert len(summary["matrix"]) == 36 and len(summary["comparisons"]) == 3
    assert sum(r["status"] == "PENDING" for r in summary["matrix"]) == 21
    assert (
        len({matrix.key(r) for r in [*plan["reused_runs"], *plan["new_jobs"]] if r["arm"] != "r1"})
        == 108
    )
