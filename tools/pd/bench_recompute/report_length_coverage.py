#!/usr/bin/env python3
"""Audit raw length/coverage runs and render per-repeat system/mechanism heatmaps."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.pd.bench_ab.common import token_digest  # noqa: E402
from tools.pd.bench_recompute.length_coverage import (  # noqa: E402
    digest, encoded, load_cell, load_manifest, request_observation, validate_run,
)
from tools.pd.bench_recompute.system_report import summarize  # noqa: E402


def read_runs(inputs, manifest_path):
    manifest, sha = load_manifest(manifest_path)
    paths = set()
    for path in map(Path, inputs):
        if path.is_file():
            paths.add(path)
        elif path.is_dir():
            paths.update(path.rglob("samples.jsonl"))
        else:
            raise ValueError(f"missing input: {path}")
    output, seen_runs, identities = [], set(), set()
    cells = {}
    for sample_path in sorted(paths):
        parent = sample_path.parent
        config = json.loads((parent / "run.json").read_text())
        report = json.loads((parent / "report.json").read_text())
        cid = config.get("cell_id")
        if cid not in cells:
            cells[cid] = load_cell(manifest_path, cid)
        _, _, cell, formal, warmups = cells[cid]
        frozen = (parent / "experiment-manifest.json").read_bytes()
        if (digest(frozen) != sha or config.get("experiment_sha256") != sha
                or config.get("experiment_id") != manifest["experiment_id"]
                or digest((parent / "workload.jsonl").read_bytes()) != cell["formal"]["sha256"]
                or config.get("workload_sha256") != cell["formal"]["sha256"]
                or digest((parent / "warmup-workload.jsonl").read_bytes()) != cell["warmup"]["sha256"]):
            raise ValueError(f"frozen manifest/workload identity mismatch: {parent}")
        run_id = config.get("run_id")
        impl = config.get("implementation_sha256")
        if (not impl or impl != digest(json.dumps(config.get("implementation_files"), sort_keys=True).encode())):
            raise ValueError("implementation fingerprint is missing or inconsistent")
        if not run_id or run_id != report.get("run_id") or run_id in seen_runs:
            raise ValueError("duplicate or inconsistent run_id")
        seen_runs.add(run_id)
        rows = [json.loads(line) for line in sample_path.read_text().splitlines() if line.strip()]
        group, strategy = config["group"], config.get("b_strategy", "selective")
        phase = config.get("experiment_phase")
        if (phase not in ("pilot", "measure", "mechanism", "r1_gate", "diagnostic")
                or config.get("mode") != (phase if phase in ("r1_gate", "diagnostic") else "measure")
                or config.get("output_tokens") != 64 or config.get("concurrency") != 1
                or config.get("ratio") != .15 or config.get("check_layer") != 1
                or config.get("allow_warm_cache") or config.get("allow_repeat_targets")
                or config.get("seed") != manifest["seed"] or config.get("load_kind") != "closed_loop"):
            raise ValueError("run configuration violates frozen experiment")
        if ((phase == "mechanism" and (group != "b" or strategy != "accurate"))
                or (phase != "mechanism" and strategy != "selective")):
            raise ValueError("run phase/strategy identity mismatch")
        key = phase, cid, config["repeat"], group, strategy
        if key in identities:
            raise ValueError(f"duplicate cell/phase/repeat/group/strategy run: {key}")
        identities.add(key)
        prompts = {c.case_id: c for c in formal}
        schedule = config["schedule"]
        jobs = {f"job-{i}": item["case_id"] for i, item in enumerate(schedule)}
        if (not schedule or len(jobs) > len(formal) or len(set(jobs.values())) != len(jobs)
                or not set(jobs.values()) <= prompts.keys()):
            raise ValueError("invalid frozen distinct-target schedule")
        observed = set()
        for row in rows:
            if (row.get("run_id") != run_id or row.get("experiment_sha256") != sha
                    or row.get("workload_sha256") != cell["formal"]["sha256"]
                    or row.get("cell_id") != cid or row.get("experiment_phase") != phase
                    or row.get("group") != group or row.get("repeat") != config["repeat"]
                    or row.get("implementation_sha256") != config.get("implementation_sha256")):
                raise ValueError("sample and run manifest identity disagree")
            if row["phase"] in ("measure", "r1_gate", "diagnostic"):
                case = prompts.get(row["case_id"])
                if (case is None or row["job_id"] in observed or jobs.get(row["job_id"]) != case.case_id
                        or row["prompt_sha256"] != token_digest(case.input_token_ids)
                        or row["expected_matched_tokens"] != cell["hit_tokens"]
                        or row["input_tokens"] != cell["input_tokens"]
                        or row["phase"] != config["mode"] or row.get("check_layer") != 1
                        or row["requested_output_tokens"] != 64):
                    raise ValueError("formal sample differs from planned case/job/N/H/output")
                expected_strategy = "official" if group == "a" else strategy
                expected_ratio = (None if strategy == "accurate" else 1 if phase == "r1_gate" else .15)
                if (row.get("execution_strategy") != expected_strategy
                        or group == "b" and row.get("ratio") != expected_ratio):
                    raise ValueError("sample policy/strategy differs from manifest")
                observed.add(row["job_id"])
        # Validate token lengths, ordering, partial failures, r=1 reference links and profiles.
        summary = summarize(rows)
        validity = validate_run(rows, report.get("health_before"), report.get("health_window_start"),
            report.get("health_after"), group=group, strategy=strategy, expected_count=len(jobs))
        prep = [r for r in rows if r["phase"] == "source_warmfill"]
        warm = [r for r in rows if r["phase"] == "warmup"]
        if (len(warm) != len(warmups)
                or {r["prompt_sha256"] for r in warm} != {token_digest(c.input_token_ids) for c in warmups}
                or any(not r["ok"] or r["requested_output_tokens"] != 64 for r in warm)
                or len(prep) != (2 if group == "a" else 1)
                or any(not r["ok"] or r["requested_output_tokens"] != 2 for r in prep)
                or any(r["prompt_sha256"] != manifest["source_sha256"] for r in prep)
                or group == "a" and {r.get("backend_index") for r in prep} != {0, 1}):
            validity["reasons"].append("source preparation or held-out warmup evidence incomplete")
        if report["status"] != "COMPLETE":
            validity["reasons"].append(f"run status {report['status']}")
        if validity["reasons"]:
            validity["status"] = "CONTROLLED_COVERAGE_NOT_ACHIEVED"
        output.append({"path": str(parent), "run_id": run_id, "cell_id": cid,
            "group": group, "strategy": strategy, "phase": phase, "repeat": config["repeat"],
            "rows": rows, "summary": summary, "validity": validity,
            "observations": report.get("observations"),
            "source_preparation": {**(report.get("source_preparation") or {}),
                "source_http_wall_ms": sum((r["finished_s"] - r["started_s"]) * 1000 for r in prep),
                "held_out_http_wall_ms": sum((r["finished_s"] - r["started_s"]) * 1000 for r in warm),
                "timing_scope": "sum of client HTTP request spans; excludes service boot and inter-request health calls"},
            "health_before": report.get("health_before"), "health_after": report.get("health_after")})
    return output


def gate_coverage(runs):
    covered = set()
    for run in runs:
        if run["phase"] != "r1_gate" or run["summary"]["r1_gate"]["status"] != "PASS":
            continue
        if run["validity"]["status"] != "VALID":
            continue
        for row in run["rows"]:
            if row["phase"] == "r1_gate" and row.get("r1_equal"):
                selected = (row.get("metadata", {}).get("diagnostics") or {}).get("metrics", {}).get("selected_tokens")
                if row["expected_matched_tokens"] and selected != row["input_tokens"]:
                    continue
                covered.add((row["cell_id"], row["case_id"], row["prompt_sha256"],
                             row["check_layer"], row["requested_output_tokens"], row.get("implementation_sha256")))
    return covered


def compare_arms(left, right, *, expected_count=None):
    """Keep every attempted denominator; latency is successful pairs only."""
    a = {r["job_id"]: r for r in left if r["phase"] == "measure"}
    b = {r["job_id"]: r for r in right if r["phase"] == "measure"}
    times_a, times_b, wrong = [], [], 0
    for job in a.keys() & b.keys():
        x, y = a[job], b[job]
        if any(x.get(k) != y.get(k) for k in ("case_id", "prompt_sha256", "workload_sha256",
                "experiment_sha256", "implementation_sha256", "input_tokens", "expected_matched_tokens", "requested_output_tokens")):
            wrong += 1
        elif x["ok"] and y["ok"]:
            times_a.append(1000 * (x["token_times_s"][0] - x["scheduled_s"]))
            times_b.append(1000 * (y["token_times_s"][0] - y["scheduled_s"]))
    av = statistics.median(times_a) if times_a else None
    bv = statistics.median(times_b) if times_b else None
    recorded = len(a.keys() | b.keys())
    planned = max(recorded, expected_count or 0)
    return {"planned_pairs": planned, "unrecorded_jobs": planned - recorded,
            "paired_attempts": len(a.keys() & b.keys()),
            "unpaired_jobs": len(a.keys() ^ b.keys()), "mismatched_identity": wrong,
            "successful_pairs": len(times_a), "left_ttft_p50_ms": av, "right_ttft_p50_ms": bv,
            "ttft_reduction_pct": 100 * (1 - bv / av) if av else None,
            "scope": "successful paired latency; all failures/unpaired attempts retained"}


def build_report(manifest_path, runs):
    manifest, sha = load_manifest(manifest_path)
    covered = gate_coverage(runs)
    index = {(r["phase"], r["cell_id"], r["repeat"], r["group"], r["strategy"]): r for r in runs}
    comparisons, mechanism = [], []
    repeats = sorted({0, 1, 2} | {r["repeat"] for r in runs if r["phase"] in ("measure", "mechanism")})
    for phase in ("pilot", "measure"):
        phase_repeats = [0] if phase == "pilot" else repeats
        for c in manifest["cells"]:
            for repeat in phase_repeats:
                left = index.get((phase, c["cell_id"], repeat, "a", "selective"))
                right = index.get((phase, c["cell_id"], repeat, "b", "selective"))
                pair = compare_arms(left["rows"] if left else [], right["rows"] if right else [],
                                    expected_count=8 if phase == "pilot" else c["target_count"])
                reasons = [f"missing {g} run" for g, arm in (("A", left), ("B", right)) if arm is None]
                if pair["unpaired_jobs"] or pair["unrecorded_jobs"] or pair["mismatched_identity"]:
                    reasons.append("incomplete or mismatched planned A/B pairing")
                for arm in (left, right):
                    if arm:
                        reasons.extend(arm["validity"]["reasons"])
                uncertified = []
                if right:
                    uncertified = [r["case_id"] for r in right["rows"] if r["phase"] == "measure"
                        and (r["cell_id"], r["case_id"], r["prompt_sha256"], r["check_layer"], 64,
                             r.get("implementation_sha256")) not in covered]
                comparisons.append({"cell_id": c["cell_id"], "input_tokens": c["input_tokens"],
                    "hit_tokens": c["hit_tokens"], "coverage": c["coverage"], "phase": phase, "repeat": repeat,
                    **pair, "controlled_coverage": "VALID" if not reasons else "CONTROLLED_COVERAGE_NOT_ACHIEVED",
                    "reasons": sorted(set(reasons)), "r1_uncovered_cases": uncertified,
                    "r1_status": "COVERED" if right and not uncertified else "UNASSESSED"})
    for c in manifest["cells"]:
        if c["input_tokens"] not in (1024, 8192) or c["coverage"] not in (0, .25, .75):
            continue
        for repeat in repeats:
            exact = index.get(("mechanism", c["cell_id"], repeat, "b", "accurate"))
            selective = index.get(("measure", c["cell_id"], repeat, "b", "selective"))
            reasons = [f"missing {s} run" for s, r in (("accurate", exact), ("selective", selective)) if r is None]
            for arm in (exact, selective):
                if arm:
                    reasons.extend(arm["validity"]["reasons"])
            pair = compare_arms(exact["rows"] if exact else [], selective["rows"] if selective else [],
                                expected_count=c["target_count"])
            if pair["unpaired_jobs"] or pair["unrecorded_jobs"] or pair["mismatched_identity"]:
                reasons.append("incomplete or mismatched B mechanism pairing")
            r1_ok = selective is not None and all(
                (r["cell_id"], r["case_id"], r["prompt_sha256"], r["check_layer"], 64,
                 r.get("implementation_sha256")) in covered
                for r in selective["rows"] if r["phase"] == "measure")
            mechanism.append({"cell_id": c["cell_id"], "repeat": repeat,
                "comparison": "B accurate vs B selective; reuses main B data",
                **pair,
                "controlled_coverage": "VALID" if not reasons else "CONTROLLED_COVERAGE_NOT_ACHIEVED",
                "r1_status": "COVERED" if r1_ok else "UNASSESSED",
                "reasons": sorted(set(reasons)),
                "missing_runs": [s for s, r in (("accurate", exact), ("selective", selective)) if r is None]})
    summaries, requests = [], []
    for run in runs:
        summaries.append({k: v for k, v in run.items() if k not in ("rows", "summary", "health_before", "health_after")}
                         | {"metrics": run["summary"]["measurement"], "r1_gate": run["summary"]["r1_gate"]})
        for row in run["rows"]:
            if row["phase"] in ("measure", "r1_gate", "diagnostic"):
                requests.append({"run_id": run["run_id"], "cell_id": run["cell_id"],
                    "group": run["group"], "strategy": run["strategy"], "phase": run["phase"],
                    "repeat": run["repeat"], "case_id": row["case_id"], "ok": row["ok"],
                    "error_type": row.get("error_type"), **request_observation(row)})
    return {"schema_version": 1, "experiment_id": manifest["experiment_id"], "experiment_sha256": sha,
        "quality_gate": "UNASSESSED", "performance_gate": "UNASSESSED", "promotion_authorized": False,
        "resources": manifest["resources"], "runs": summaries, "requests": requests,
        "system_comparisons": comparisons, "mechanism_comparisons": mechanism,
        "scope": "synthetic c1; per-repeat P50; P95 exploratory; A/B whole-system attribution only"}


def render_html(report):
    sections = []
    for phase in ("pilot", "measure"):
        for repeat in sorted({r["repeat"] for r in report["system_comparisons"] if r["phase"] == phase}):
            rows = [r for r in report["system_comparisons"] if r["phase"] == phase and r["repeat"] == repeat]
            coverages = sorted({r["coverage"] for r in rows})
            table = ["<table><tr><th>N / C</th>" + "".join(f"<th>{c:.2%}</th>" for c in coverages) + "</tr>"]
            for n in sorted({r["input_tokens"] for r in rows}):
                table.append(f"<tr><th>{n}</th>")
                for c in coverages:
                    row = next((r for r in rows if r["input_tokens"] == n and r["coverage"] == c), {})
                    value = row.get("ttft_reduction_pct")
                    label = "unavailable" if value is None else f"{value:+.2f}%"
                    valid = row.get("controlled_coverage") == "VALID"
                    colour = "#eee" if value is None else "#e0f1df" if value > 0 else "#f9dddd"
                    detail = html.escape("; ".join(row.get("reasons", [])))
                    label += "<br>" + ("valid" if valid else "coverage incomplete")
                    label += "<br>r1: " + html.escape(row.get("r1_status", "UNASSESSED"))
                    table.append(f'<td style="background:{colour}" title="{detail}">{label}</td>')
                table.append("</tr>")
            sections.append(f"<h2>{phase}, repeat {repeat}: TTFT P50 reduction (A→B)</h2>" + "".join(table) + "</table>")
    mech = "<table><tr><th>Cell</th><th>Repeat</th><th>B exact→selective reduction</th><th>Missing</th></tr>"
    for r in report["mechanism_comparisons"]:
        v = r["ttft_reduction_pct"]
        label = "unavailable" if v is None else f"{v:+.2f}%"
        detail = ("; ".join(r["reasons"]) or r["controlled_coverage"]) + "; r1: " + r["r1_status"]
        mech += f"<tr><td>{html.escape(r['cell_id'])}</td><td>{r['repeat']}</td><td>{label}</td><td>{html.escape(detail)}</td></tr>"
    return ("<!doctype html><meta charset='utf-8'><title>Length × coverage experiment</title>"
        "<style>body{font:15px system-ui;max-width:1100px;margin:32px auto}table{border-collapse:collapse}"
        "td,th{border:1px solid #bbb;padding:12px;text-align:center}h2{margin-top:32px}</style>"
        "<h1>Length × coverage</h1><p>Synthetic quality / performance acceptance: UNASSESSED. "
        "Negative values and incomplete cells retained. P95 exploratory. No GPU validation inferred from CPU tests.</p>"
        + "".join(sections) + "<h2>B mechanism control</h2>" + mech + "</table>")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--html-output", type=Path)
    args = p.parse_args(argv)
    html_path = args.html_output or args.output.with_suffix(".html")
    if args.output.exists() or html_path.exists() or args.output.resolve() == html_path.resolve():
        p.error("refusing to overwrite outputs")
    result = build_report(args.manifest, read_runs(args.inputs, args.manifest))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        handle.write(encoded(result))
    with html_path.open("x") as handle:
        handle.write(render_html(result))
    print(f"UNASSESSED: {args.output}; {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
