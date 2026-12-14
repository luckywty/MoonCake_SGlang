"""Frozen B0/B1/B2 experiment. Select historical samples by their audited run IDs."""

from __future__ import annotations

import json
import random
from pathlib import Path

from tools.pd.bench_recompute.length_coverage import (
    RESOURCES,
    cell_name,
    digest,
    encoded,
    implementation_fingerprint,
    load_manifest,
    validate_cell_health,
)
from tools.pd.bench_recompute.report_length_coverage import gate_coverage, read_runs

# These fingerprints bind the continuation to the original validated history, even
# when it is relocated. The second covers the 45 sorted descriptors in plan.json.
SUMMARY_SHA = "8c92beb359ea47a96cccfce59774b38a099736a7f60c567ede770d505c86e0fd"
SAMPLES_SHA = "40b4763ec905c9e54d9e4dc2e5dda3ecf7a2a38ed276bd105abd7ba51a8d36f1"
CELLS = tuple(cell_name(n, n * i // 4) for n in (1024, 2048, 4096) for i in range(4))
OLD_ACCURATE = {"n1024-h0", "n1024-h256", "n1024-h768"}
ARMS = ("B0", "B1", "B2")


def key(row):
    return row["cell_id"], row["arm"], row["repeat"]


def new_jobs(cells, seed):
    """Preserve the design's fixed order, including alternation within a pair."""
    jobs = []

    def add(cid, arm, rep):
        cell = cells[cid]
        n, h = cell["input_tokens"], cell["hit_tokens"]
        phase = {"r1": "r1_gate", "B0": "mechanism", "B2": "measure"}[arm]
        strategy = "accurate" if arm == "B0" else "selective"
        path = "accurate" if arm == "B0" else "pipeline" if h else "fallback"
        selected = n if arm == "r1" else n - h + int(h * RESOURCES["ratio"])
        jobs.append(
            {
                "job_order": len(jobs) + 1,
                "status": "PLANNED",
                "cell_id": cid,
                "input_tokens": n,
                "coverage_pct": int(cell["coverage"] * 100),
                "hit_tokens": h,
                "arm": arm,
                "repeat": rep,
                "group": "b",
                "experiment_phase": phase,
                "b_strategy": strategy,
                "expected_path": path,
                "expected_selected_tokens": selected if path == "pipeline" else "",
                "formal_requests": 0 if arm == "r1" else 16,
                "correctness_requests": 32 if arm == "r1" else 0,
                "held_out_warmups": 8,
                "source_warmfill": 1,
                "output_subdirectory": f"{phase}/{cid}-b-{strategy}-repeat{rep}",
            }
        )

    for cid in CELLS:
        add(cid, "r1", 0)
    for rep in range(3):
        order = list(CELLS)
        random.Random(f"{seed}/{rep}/cell-order").shuffle(order)
        for cid in order:
            arms = ("B2", "B0") if (CELLS.index(cid) + rep) % 2 else ("B0", "B2")
            for arm in arms:
                if arm != "B0" or cid not in OLD_ACCURATE:
                    add(cid, arm, rep)
    return jobs


def targets(run):
    return [r for r in run["rows"] if r["phase"] in ("measure", "r1_gate")]


def audit(run, item, implementation, order):
    """Additional matrix checks on top of read_runs' policy, lifecycle and file audit."""
    arm = item["arm"]
    phase = {"B0": "mechanism", "B1": "measure", "B2": "measure", "r1": "r1_gate"}[arm]
    expected = ("b", item["cell_id"], item["repeat"], phase)
    if tuple(run[k] for k in ("group", "cell_id", "repeat", "phase")) != expected:
        raise ValueError(f"unexpected run identity for {key(item)}")
    if run["validity"]["status"] != "VALID":
        raise ValueError(f"invalid {key(item)}: {run['validity']['reasons']}")
    validate_cell_health(run["health_before"], "b")
    rows = targets(run)
    if len(rows) != 16 or [r["case_id"] for r in rows] != order:
        raise ValueError(f"missing or reordered targets for {key(item)}")
    if any(r["implementation_sha256"] != implementation for r in rows):
        raise ValueError(f"implementation mismatch for {key(item)}")
    if arm == "r1":
        refs = [r for r in run["rows"] if r["phase"] == "r1_reference"]
        if len(refs) != 16 or len(gate_coverage([run])) != 16:
            raise ValueError(f"r=1 gate failed for {item['cell_id']}")
        for ref in refs:
            meta = ref["metadata"]
            metrics = (meta.get("diagnostics") or {}).get("metrics", {})
            if (
                meta.get("cache_policy") != "REQUEST_ONLY"
                or meta.get("handoff_version") != 2
                or metrics.get("accurate_full_prefill_tokens") != ref["input_tokens"]
            ):
                raise ValueError("r=1 requires a fresh full-Prefill reference")
    for row in run["rows"]:
        if row["phase"] not in ("warmup", "measure", "r1_gate"):
            continue
        meta = row["metadata"]
        metrics = (meta.get("diagnostics") or {}).get("metrics", {})
        if metrics.get("profile_enabled"):
            raise ValueError("profiling data cannot enter the matrix")
        pipeline = arm in ("B2", "r1") and row["expected_matched_tokens"] > 0
        if pipeline:
            if (
                metrics.get("kv_pipeline_enabled"),
                metrics.get("kv_loaded_layers"),
                metrics.get("kv_prefetch_depth"),
            ) != (1, 35, 1):
                raise ValueError(f"expected 35-layer pipeline for {row['case_id']}")
        elif metrics.get("kv_pipeline_enabled"):
            raise ValueError(f"unexpected pipeline for {row['case_id']}")
        if arm == "B0" and meta.get("requested_policy") is not None:
            raise ValueError("accurate control requested recomputation")


def history(root, manifest, manifest_sha):
    """Use retry05 controls where available. Don't pool duplicate retry04 B1 runs."""
    raw = (root / "summary-retry05.json").read_bytes()
    if digest(raw) != SUMMARY_SHA:
        raise ValueError("unexpected historical summary SHA-256")
    report = json.loads(raw)
    if report["experiment_sha256"] != manifest_sha:
        raise ValueError("historical input manifest mismatch")
    original = Path(report["continuation"]["original_controller"]).parent
    implementation = report["continuation"]["source_implementation_sha256"]
    catalog = {r["run_id"]: r for r in report["runs"] + report["supplemental_control_runs"]}

    def sample(run):
        relative = Path(run["path"]).relative_to(original) / "samples.jsonl"
        return root / relative

    references = []
    # The main matrix contains superseded B1 controls for the three paired cells.
    pairs = [
        p
        for p in report["system_comparisons"]
        if p["phase"] == "measure" and p["cell_id"] not in OLD_ACCURATE
    ]
    for pair in pairs + report["mechanism_comparisons"]:
        cid = pair["cell_id"]
        if cid not in CELLS:
            continue
        if pair["controlled_coverage"] != "VALID" or pair["r1_status"] != "COVERED":
            raise ValueError(f"invalid historical pair for {cid}")
        left, right = pair["paired_run_ids"]
        for arm, rid in [("B0", left), ("B1", right)] if cid in OLD_ACCURATE else [("B1", right)]:
            path = sample(catalog[rid])
            references.append(
                {
                    "cell_id": cid,
                    "arm": arm,
                    "repeat": pair["repeat"],
                    "cohort": pair["cohort"],
                    "run_id": rid,
                    "path": str(path.relative_to(root)),
                    "samples_sha256": digest(path.read_bytes()),
                }
            )
    if digest(encoded(sorted(references, key=lambda x: x["run_id"]))) != SAMPLES_SHA:
        raise ValueError("historical samples or cohort assignments differ from the frozen plan")
    gate_paths = [
        sample(r) for r in report["runs"] if r["phase"] == "r1_gate" and r["cell_id"] in CELLS
    ]
    runs = read_runs(gate_paths + [root / r["path"] for r in references], manifest)
    covered = gate_coverage(runs)
    by_id = {r["run_id"]: r for r in runs}
    schedules, reused = {}, {}
    for ref in sorted(references, key=key):
        run = by_id[ref["run_id"]]
        rows = targets(run)
        order = schedules.setdefault(
            f"{ref['cell_id']}/repeat{ref['repeat']}", [r["case_id"] for r in rows]
        )
        audit(run, ref, implementation, order)
        if any(
            (ref["cell_id"], r["case_id"], r["prompt_sha256"], 1, 64, implementation) not in covered
            for r in rows
        ):
            raise ValueError(f"missing historical r=1 coverage for {key(ref)}")
        reused[key(ref)] = run
    model = report["continuation"]["new_preflight"]["model_geometry"]
    return sorted(references, key=key), reused, schedules, implementation, model


def build_plan(root, manifest):
    frozen, sha = load_manifest(manifest)
    cells = {c["cell_id"]: c for c in frozen["cells"] if c["cell_id"] in CELLS}
    refs, reused, orders, old, model = history(root, manifest, sha)
    jobs = new_jobs(cells, frozen["seed"])
    expected = {(cid, arm, rep) for cid in CELLS for arm in ARMS for rep in range(3)}
    new = [key(j) for j in jobs if j["arm"] != "r1"]
    if len(new) != len(set(new)) or set(new) != expected - reused.keys():
        raise ValueError("incomplete or duplicate B0/B1/B2 plan")
    plan = {
        "schema_version": 1,
        "experiment_id": frozen["experiment_id"],
        "manifest_sha256": sha,
        "source_sha256": frozen["source_sha256"],
        "resources": RESOURCES,
        "seed": frozen["seed"],
        "historical_summary_sha256": SUMMARY_SHA,
        "historical_implementation_sha256": old,
        "expected_model": {k: v for k, v in model.items() if k != "model_path"},
        "implementation_sha256": implementation_fingerprint()[1],
        "new_jobs": jobs,
        "reused_runs": refs,
        "case_order_per_cell_repeat": orders,
        "planned_formal_runs": len(new),
        "planned_gate_runs": len(jobs) - len(new),
        "planned_formal_requests": sum(j["formal_requests"] for j in jobs),
        "planned_gate_requests": sum(j["correctness_requests"] for j in jobs),
        "reused_requests": len(refs) * 16,
    }
    return plan, reused
