"""Aggregate only validated, matched repeats. Keep hardware and strategy explicit."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from pathlib import Path
from statistics import median

from tools.pd.bench_recompute.length_coverage import encoded, request_observation
from tools.pd.bench_recompute.matrix import ARMS, CELLS, key, targets
from tools.pd.bench_recompute.report_length_coverage import compare_arms


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else encoded(data))
    tmp.replace(path)


def csv_file(path, rows):
    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(path, output.getvalue().encode("utf-8-sig"))


def metrics(run):
    summary = run["summary"]["measurement"]
    values = {
        f"{name}_{q}_ms": summary[name + "_ms"][q]
        for name in ("ttft", "e2e", "tpot", "first_itl", "itl")
        for q in ("p50", "p95")
    }
    for name in ("output_tok_per_s_full_drain", "successful_req_per_s_full_drain", "success_rate"):
        values[name] = summary[name]
    for name, dist in sorted(summary["stages_ms"].items()):
        values[name + "_p50_ms"] = dist["p50"]
    observations = [request_observation(r) for r in targets(run)]
    for field in ("matched_tokens", "selected_tokens", "p_batch_size"):
        samples = [r[field] for r in observations]
        values[field] = median(samples) if None not in samples else None
    for kind in observations[0]["copy_payloads"]:
        for field in ("payload_bytes", "local_payload_bytes", "remote_payload_bytes"):
            samples = [(r["copy_payloads"][kind] or {}).get(field) for r in observations]
            # Keep unknown values null, especially for no-hit/accurate requests.
            values[f"{kind}_{field}_p50"] = median(samples) if None not in samples else None
    return values


def aggregate(rows, names):
    result = {}
    for field in names:
        values = [row[field] for row in rows if row[field] is not None]
        for suffix, fn in (("", median), ("_min", min), ("_max", max)):
            result[field + suffix] = fn(values) if values and len(values) == len(rows) else None
    return result


def compare_outputs(left, right):
    """B1 vs B2 is a token check across versions, not a latency attribution."""
    pairs = []
    for x, y in zip(targets(left), targets(right), strict=True):
        if any(x[k] != y[k] for k in ("case_id", "prompt_sha256", "workload_sha256", "job_id")):
            raise ValueError("B1/B2 target identity mismatch")
        differences = [
            i for i, (a, b) in enumerate(zip(x["token_ids"], y["token_ids"], strict=True)) if a != b
        ]
        pairs.append(
            {
                "case_id": x["case_id"],
                "different_tokens": len(differences),
                "first_difference_zero_based": differences[0] if differences else None,
            }
        )
    return pairs


def summarize_matrix(plan, runs):
    """runs maps (cell, arm, repeat) to audited performance runs, excluding gates."""
    cohorts = {key(r): r["cohort"] for r in plan["reused_runs"]}
    cells = {j["cell_id"]: j for j in plan["new_jobs"]}
    by_arm, detail, matrix = defaultdict(list), {}, []
    for (cid, arm, rep), run in sorted(runs.items()):
        k = cid, arm, rep
        cohort = cohorts[k] if k in cohorts else run["cohort"]
        row = {
            "cell_id": cid,
            "arm": arm,
            "repeat": rep,
            "cohort": cohort,
            "run_id": run["run_id"],
            "path": run["path"],
            **metrics(run),
        }
        detail[k] = row
        by_arm[cid, arm, cohort].append(row)
    if len({r["run_id"] for r in detail.values()}) != len(detail):
        raise ValueError("duplicate run ID in matrix")
    names = list(metrics(next(iter(runs.values()))))
    paired, outputs = [], []
    by_pair = defaultdict(list)
    for cid in CELLS:
        cell = {k: cells[cid][k] for k in ("cell_id", "input_tokens", "coverage_pct", "hit_tokens")}
        for arm in ARMS:
            groups = [g for g in by_arm if g[:2] == (cid, arm)]
            historical = sum((cid, arm, rep) in cohorts for rep in range(3))
            for g in groups or [(cid, arm, "new")]:
                rows = by_arm[g]
                status = "PENDING"
                if len(groups) > 1:
                    status = "SPLIT"
                elif rows:
                    status = "COMPLETE" if len(rows) == 3 else "PARTIAL"
                matrix.append(
                    {
                        **cell,
                        "arm": arm,
                        "action": "REUSE" if historical else "PLAN",
                        "cohort": g[2],
                        "historical_runs": historical,
                        "planned_runs": 3 - historical,
                        "repeats": len(rows),
                        "status": status,
                        **aggregate(rows, names),
                    }
                )
        for rep in range(3):
            if (cid, "B2", rep) in runs:
                for diff in compare_outputs(runs[cid, "B1", rep], runs[cid, "B2", rep]):
                    outputs.append({"cell_id": cid, "repeat": rep, **diff})
            for base, variant in (("B0", "B1"), ("B0", "B2"), ("B1", "B2")):
                a, b = (cid, base, rep), (cid, variant, rep)
                if a not in runs or b not in runs:
                    continue
                x, y = detail[a], detail[b]
                same = x["cohort"] == y["cohort"]
                info = {
                    **cell,
                    "baseline": base,
                    "variant": variant,
                    "baseline_cohort": x["cohort"],
                    "variant_cohort": y["cohort"],
                    "scope": "HISTORICAL_ONLY"
                    if not same
                    else "FALLBACK"
                    if not cell["hit_tokens"]
                    else "SAME_COHORT",
                }
                change = {"ttft_reduction_pct": None, "output_throughput_change_pct": None}
                if same:
                    match = compare_arms(runs[a]["rows"], runs[b]["rows"], expected_count=16)
                    if match["successful_pairs"] != 16:
                        raise ValueError(f"unmatched same-cohort inputs: {cid}, repeat {rep}")
                    rate = "output_tok_per_s_full_drain"
                    change.update(
                        ttft_reduction_pct=match["ttft_reduction_pct"],
                        output_throughput_change_pct=100 * (y[rate] / x[rate] - 1),
                    )
                paired.append(
                    {
                        **info,
                        "repeat": rep,
                        "baseline_ttft_ms": x["ttft_p50_ms"],
                        "variant_ttft_ms": y["ttft_p50_ms"],
                        **change,
                    }
                )
                by_pair[tuple(info.items())].append(change)
    comparisons = []
    for info, changes in by_pair.items():
        stats = aggregate(changes, changes[0].keys())
        lo, hi = stats["ttft_reduction_pct_min"], stats["ttft_reduction_pct_max"]
        direction = None
        if lo is not None and len(changes) == 3:
            direction = "FASTER" if lo > 0 else "SLOWER" if hi < 0 else "MIXED_OR_TIED"
        comparisons.append(
            {**dict(info), "repeats": len(changes), **stats, "ttft_direction": direction}
        )
    return {
        "matrix": matrix,
        "runs": list(detail.values()),
        "comparisons": comparisons,
        "paired_repeats": paired,
        "token_comparisons": outputs,
        "output_pairs": len(outputs),
        "different_output_pairs": sum(r["different_tokens"] > 0 for r in outputs),
        "quality_gate": "UNASSESSED",
        "performance_gate": "UNASSESSED",
        "scope": "Synthetic c1. Cross-cohort comparisons are descriptive only. "
        "Zero hits measure fallback. P95 is exploratory. Aggregation is by repeat.",
    }


def save_report(directory: Path, plan, runs, progress):
    report = {**progress, **summarize_matrix(plan, runs)}
    for name in ("matrix", "runs", "comparisons", "paired_repeats", "token_comparisons"):
        csv_file(directory / f"{name}.csv", report[name])
    write(directory / "summary.json", report)
