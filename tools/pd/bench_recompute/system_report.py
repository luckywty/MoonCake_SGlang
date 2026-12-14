"""P5 system metrics from every attempted request, with explicit gate policy.

Group A is the official two-Unified system; group B is the P/D experiment.
Comparisons describe these complete systems and do not attribute gains to DRAM.
Request IDs pair a fixed workload across runs, not simultaneous independent
observations. This module imports neither torch nor a model/runtime package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TIMINGS = ("t_p_prefill", "t_p_d2h_commit", "t_proxy_d_queue",
           "t_d_h2d_install", "t_d_step2")
KEYS = ("variant_id", "repeat", "load_kind", "load_level", "case_id", "cohort", "purpose",
        "experiment_id", "cell_id", "experiment_phase")
POLICY_FIELDS = {"schema_version", "min_repeats", "min_quality_cases",
    "min_baseline_task_accuracy", "max_task_accuracy_drop", "min_success_rate",
    "min_ttft_reduction_pct", "required_variant_ids", "required_benefit_strata"}


class SystemPolicy(dict):
    """Ordinary JSON policy values plus the exact frozen input-file digest."""

    def __init__(self, values, sha256):
        super().__init__(values)
        self.sha256 = sha256
        self._canonical_sha256 = hashlib.sha256(json.dumps(
            self, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def policy_sha256(policy):
    """Use file bytes when loaded; explicit in-memory declarations use canonical JSON."""
    canonical = hashlib.sha256(json.dumps(
        policy, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if isinstance(policy, SystemPolicy) and canonical != policy._canonical_sha256:
        raise ValueError("system policy values changed after loading the frozen input")
    return getattr(policy, "sha256", None) or canonical


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def _distribution(values, *, milliseconds=False):
    scale = 1000 if milliseconds else 1
    return {"samples": len(values), **{
        key: value * scale if value is not None else None
        for key, value in (("p50", _quantile(values, .5)), ("p95", _quantile(values, .95)),
                           ("p99", _quantile(values, .99)), ("max", max(values) if values else None))}}


def _validate_policy(policy):
    if not isinstance(policy, dict) or set(policy) != POLICY_FIELDS:
        raise ValueError(f"system policy requires exactly {sorted(POLICY_FIELDS)}")
    if type(policy["schema_version"]) is not int or policy["schema_version"] != 1:
        raise ValueError("unsupported system policy schema_version")
    for key in ("min_repeats", "min_quality_cases"):
        if type(policy[key]) is not int or policy[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("min_baseline_task_accuracy", "max_task_accuracy_drop", "min_success_rate"):
        if not _number(policy[key]) or not 0 <= policy[key] <= 1:
            raise ValueError(f"{key} must be a finite fraction in [0,1]")
    if not _number(policy["min_ttft_reduction_pct"]) or policy["min_ttft_reduction_pct"] < 0:
        raise ValueError("min_ttft_reduction_pct must be finite and nonnegative")
    variants = policy["required_variant_ids"]
    if (not isinstance(variants, list) or not variants
            or any(not isinstance(v, str) or not v for v in variants)
            or len(set(variants)) != len(variants)):
        raise ValueError("required_variant_ids must be distinct nonempty strings")
    strata = policy["required_benefit_strata"]
    if not isinstance(strata, list) or not strata:
        raise ValueError("required_benefit_strata must be a nonempty list")
    seen = set()
    for stratum in strata:
        if (not isinstance(stratum, dict) or set(stratum) != {"cohort", "load_kind", "load_level"}
                or any(not isinstance(v, str) or not v for v in stratum.values())
                or stratum["load_kind"] not in ("closed_loop", "poisson")):
            raise ValueError("each benefit stratum requires cohort/load_kind/load_level strings")
        key = tuple(stratum[k] for k in ("cohort", "load_kind", "load_level"))
        if key in seen:
            raise ValueError("duplicate required benefit stratum")
        seen.add(key)
    return policy


def load_system_policy(path: Path | None) -> dict | None:
    if path is None:
        return None
    raw = Path(path).read_bytes()
    return SystemPolicy(_validate_policy(json.loads(raw)), hashlib.sha256(raw).hexdigest())


def _validate_record(record):
    if not isinstance(record, dict) or record.get("group") not in ("a", "b"):
        raise ValueError("system records require group a or b")
    for key in ("case_id", "variant_id", "load_level", "cohort", "job_id"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError(f"system record requires nonempty {key}")
    digest = record.get("prompt_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("system record requires a lowercase prompt_sha256")
    if not isinstance(record.get("metadata", {}), dict):
        raise ValueError("system metadata must be an object")
    diagnostics = record.get("metadata", {}).get("diagnostics") or {}
    if not isinstance(diagnostics, dict) or not isinstance(diagnostics.get("metrics", {}), dict):
        raise ValueError("invalid system diagnostic metadata")
    if record.get("phase") == "measure" and diagnostics.get("metrics", {}).get("profile_enabled"):
        raise ValueError("profile-enabled diagnostics cannot be formal performance measurements")
    matched = record.get("expected_matched_tokens", 0)
    if type(matched) is not int or not 0 <= matched <= record.get("input_tokens", -1):
        raise ValueError("invalid expected_matched_tokens")
    if (record.get("phase") not in ("measure", "r1_gate", "r1_reference", "diagnostic",
                                   "source_warmfill", "warmup")
            or record.get("purpose") not in ("quality", "synthetic")
            or record.get("load_kind") not in ("closed_loop", "poisson")
            or type(record.get("repeat")) is not int or record["repeat"] < 0
            or type(record.get("ok")) is not bool):
        raise ValueError("invalid system phase/purpose/load/repeat/status")
    for key in ("input_tokens", "requested_output_tokens"):
        if type(record.get(key)) is not int or record[key] < 1:
            raise ValueError(f"invalid {key}")
    scheduled, started, finished = (record.get(k) for k in ("scheduled_s", "started_s", "finished_s"))
    if (not all(_number(v) for v in (scheduled, started, finished))
            or not 0 <= scheduled <= started <= finished):
        raise ValueError("invalid ordered request wall times")
    ids, times = record.get("token_ids"), record.get("token_times_s")
    if (not isinstance(ids, list) or not isinstance(times, list) or len(ids) != len(times)
            or len(ids) > record["requested_output_tokens"]
            or any(type(t) is not int or t < 0 for t in ids)
            or any(not _number(t) or not started <= t <= finished for t in times)
            or any(b < a for a, b in zip(times, times[1:]))
            or record["ok"] and len(ids) != record["requested_output_tokens"]):
        raise ValueError("invalid token IDs/timestamps or successful output length")
    expected = record.get("expected_token_ids", [])
    if (not isinstance(expected, list) or any(type(t) is not int or t < 0 for t in expected)
            or expected and record["purpose"] != "quality"):
        raise ValueError("expected_token_ids requires explicit quality purpose")
    timings = record.get("timings", {})
    if (not isinstance(timings, dict) or set(timings) - set(TIMINGS)
            or any(not _number(v) or v < 0 for v in timings.values())):
        raise ValueError("invalid system handoff stage timing")
    for key in ("window_start_s", "window_end_s", "phase_finished_s", "drain_end_s"):
        if key in record and record[key] is not None and (not _number(record[key]) or record[key] < 0):
            raise ValueError(f"invalid {key}")
    start, end = record.get("window_start_s"), record.get("window_end_s")
    if ((start is None) != (end is None)
            or start is not None and not start < end):
        raise ValueError("window boundaries require a positive interval")
    phase_finished = record.get("phase_finished_s", record.get("drain_end_s"))
    if phase_finished is not None and phase_finished < finished:
        raise ValueError("phase finish cannot precede a request finish")


def _phase_key(record):
    return tuple(record.get(k) for k in
                 ("group", "variant_id", "repeat", "load_kind", "load_level", "run_id"))


def _stats(records):
    successful = [r for r in records if r["ok"]]
    phases = defaultdict(list)
    for record in records:
        phases[_phase_key(record)].append(record)
    full_duration = window_duration = 0.0
    window_tokens = 0
    all_windows = bool(phases)
    for rows in phases.values():
        boundaries = {(r.get("window_start_s"), r.get("window_end_s")) for r in rows}
        if len(boundaries) != 1:
            raise ValueError("one load phase must have consistent observation windows")
        start, end = next(iter(boundaries))
        first = min(r["scheduled_s"] for r in rows)
        last = max(r.get("phase_finished_s", r.get("drain_end_s", r["finished_s"])) for r in rows)
        if start is not None:
            first, last = min(first, start), max(last, end)
            window_duration += end - start
            # Include every physically received token, even from failed streams.
            window_tokens += sum(start <= t < end for r in rows for t in r["token_times_s"])
        else:
            all_windows = False
        full_duration += last - first
    received = sum(len(r["token_ids"]) for r in records)
    result = {"attempted": len(records), "successful": len(successful),
        "failed": len(records) - len(successful),
        "success_rate": len(successful) / len(records) if records else None,
        "failure_rate": 1 - len(successful) / len(records) if records else None,
        "errors": dict(Counter(r.get("error_type", "unknown") for r in records if not r["ok"])),
        "received_output_tokens_all_attempts": received,
        "successful_output_tokens": sum(len(r["token_ids"]) for r in successful),
        "full_drain_wall_s": full_duration if records else None,
        "output_tok_per_s_full_drain": received / full_duration if full_duration > 0 else None,
        "successful_req_per_s_full_drain": len(successful) / full_duration if full_duration > 0 else None,
        "window_wall_s": window_duration if all_windows else None,
        "window_output_tokens_all_attempts": window_tokens if all_windows else None,
        "output_tok_per_s_window": window_tokens / window_duration if all_windows and window_duration else None,
        "throughput_scope": "all received tokens, including partial failures; sums separate load phase durations",
        "latency_scope": "successful requests only; failed/partial requests remain in attempted and throughput counts"}
    metrics = {name: [] for name in
               ("ttft", "ttft_from_start", "e2e", "tpot", "first_itl", "itl", "client_lag")}
    for record in records:
        metrics["client_lag"].append(record["started_s"] - record["scheduled_s"])
    for record in successful:
        times = record["token_times_s"]
        metrics["ttft"].append(times[0] - record["scheduled_s"])
        metrics["ttft_from_start"].append(times[0] - record["started_s"])
        metrics["e2e"].append(record["finished_s"] - record["scheduled_s"])
        gaps = [b - a for a, b in zip(times, times[1:])]
        if gaps:
            metrics["tpot"].append(statistics.mean(gaps))
            metrics["first_itl"].append(gaps[0])
            metrics["itl"].extend(gaps)
    result.update({name + "_ms": _distribution(values, milliseconds=True)
                   for name, values in metrics.items()})
    result["stages_ms"] = {key: _distribution(
        [r.get("timings", {})[key] for r in records if key in r.get("timings", {})], milliseconds=True)
        for key in TIMINGS}
    result["stage_scope"] = "reported service wall spans; may overlap; batch spans are not summed as GPU compute"
    fused = [r for r in records if r.get("metadata", {}).get("handoff_version") == 2]
    result["actual_v2_requests"] = len(fused)
    result["accurate_or_fallback_v1_requests"] = sum(
        r.get("metadata", {}).get("handoff_version") == 1 for r in records)
    requested = [r for r in records if r["group"] == "b" and r.get("ratio") is not None]
    actual = sum(_actual_recompute(r) for r in requested)
    fallback = sum(_actual_exact(r) for r in requested)
    result.update(requested_recompute_requests=len(requested), actual_recompute_requests=actual,
        accurate_fallback_requests=fallback,
        unknown_handoff_requested_recompute_requests=len(requested) - actual - fallback,
        actual_recompute_rate=actual / len(requested) if requested else None,
        fallback_rate=fallback / len(requested) if requested else None,
        expected_hit_fallback_requests=sum(_actual_exact(r) and r.get("expected_matched_tokens", 0) > 0
                                           for r in requested))
    return result


def _actual_recompute(record):
    metadata = record.get("metadata", {})
    return (type(metadata.get("handoff_version")) is int and metadata["handoff_version"] == 2
            and metadata.get("cache_policy") == "REQUEST_ONLY")


def _actual_exact(record):
    metadata = record.get("metadata", {})
    return (type(metadata.get("handoff_version")) is int and metadata["handoff_version"] == 1
            and metadata.get("cache_policy") == "EXACT")


def _actual_full_reference(record):
    metadata = record.get("metadata", {})
    return (record.get("phase") == "r1_reference" and record.get("ratio") is None
            and metadata.get("requested_policy") is None
            and _actual_recompute(record)
            and (metadata.get("diagnostics") or {}).get("metrics", {}).get("accurate_full_prefill_tokens")
                == record.get("input_tokens"))


def summarize_diagnostics(records):
    """Keep instrumented runs separate and count shared batch spans only once.

    CUDA event spans include stream gaps. Host submission spans can overlap
    stream spans; neither is summed into an end-to-end request cost. Allocator
    peaks are process-lifetime observations, not incremental request peaks.
    """
    rows = [record for record in records if record["phase"] == "diagnostic"]
    coverage, selection, optional_ratios, batch_sizes = [], [], [], []
    request_spans, batch_spans = defaultdict(list), defaultdict(list)
    batches, peaks = {}, {}
    identity_missing = 0
    profiled_requests = 0
    for row in rows:
        metadata = row.get("metadata", {})
        diagnostics = metadata.get("diagnostics") or {}
        if not isinstance(diagnostics, dict):
            raise ValueError("invalid diagnostic payload")
        metrics, timings = diagnostics.get("metrics", {}), diagnostics.get("timings", {})
        if not isinstance(metrics, dict) or not isinstance(timings, dict):
            raise ValueError("invalid diagnostic metric/timing objects")
        for field, destination in (("matched_tokens", coverage), ("selected_tokens", selection)):
            value = metrics.get(field)
            if value is not None:
                if type(value) is not int or not 0 <= value <= row["input_tokens"]:
                    raise ValueError(f"invalid diagnostic {field}")
                destination.append(value / row["input_tokens"])
        ratio = metrics.get("ratio")
        if ratio is not None:
            if not _number(ratio) or not 0 < ratio <= 1:
                raise ValueError("invalid diagnostic optional ratio")
            optional_ratios.append(ratio)
        size = metrics.get("batch_size")
        if size is not None:
            if type(size) is not int or size < 1:
                raise ValueError("invalid diagnostic batch size")
            batch_sizes.append(size)
        worker, sequence = metadata.get("p_worker_instance_id"), metrics.get("batch_sequence")
        identified = isinstance(worker, str) and bool(worker) and type(sequence) is int and sequence > 0
        shared = {}
        for name, value in timings.items():
            if not isinstance(name, str) or not _number(value) or value < 0 or not name.endswith("_ms"):
                raise ValueError("invalid diagnostic stage span")
            if name == "relocate_forward_sample_ms" or name.startswith(("gpu_", "cpu_")):
                shared[name] = value
            else:
                request_spans[name].append(value)
        profiled_requests += metrics.get("profile_enabled") == 1
        if identified:
            key = worker, sequence
            payload = {"batch_size": size, "batch_tokens": metrics.get("batch_tokens"), "timings": shared}
            if key in batches and batches[key] != payload:
                raise ValueError("members of one batch disagree on shared diagnostic spans/geometry")
            batches[key] = payload
        elif shared or size is not None:
            identity_missing += 1
        if isinstance(worker, str) and worker:
            process_peak = peaks.setdefault(worker, {})
            for name in ("gpu_lifetime_peak_allocated_bytes", "gpu_lifetime_peak_reserved_bytes"):
                value = metrics.get(name)
                if value is not None:
                    if type(value) is not int or value < 0:
                        raise ValueError("invalid diagnostic lifetime allocator peak")
                    process_peak[name] = max(value, process_peak.get(name, 0))
    for payload in batches.values():
        for name, value in payload["timings"].items():
            batch_spans[name].append(value)
    return {"request_count": len(rows), "successful_requests": sum(row["ok"] for row in rows),
        "failed_requests": sum(not row["ok"] for row in rows),
        "actual_recompute_requests": sum(_actual_recompute(row) for row in rows),
        "profiled_requests": profiled_requests,
        "actual_coverage": _distribution(coverage),
        "selected_input_fraction": _distribution(selection),
        "requested_optional_ratio": _distribution(optional_ratios),
        "batch_size_request_weighted": _distribution(batch_sizes),
        "batch_size_batch_weighted": _distribution(
            [payload["batch_size"] for payload in batches.values() if payload["batch_size"] is not None]),
        "unique_batches": len(batches), "batch_identity_missing_requests": identity_missing,
        "request_stage_ms": {name: _distribution(values) for name, values in sorted(request_spans.items())},
        "shared_batch_stage_ms": {name: _distribution(values) for name, values in sorted(batch_spans.items())},
        "gpu_allocator_lifetime_peaks": [{"p_worker_instance_id": worker, **values}
            for worker, values in sorted(peaks.items()) if values],
        "coverage_scope": "matched/input token fraction, not request lookup hit rate; selected/input differs from optional ratio",
        "timing_scope": "diagnostic phase only; shared spans deduplicated by P instance and batch sequence; no summed GPU cost",
        "peak_scope": "maximum per process over its observed lifetime; not per-request incremental peak"}


def _key(record, *, with_job=False):
    fields = ("variant_id", "repeat", "load_kind", "load_level")
    key = tuple(record[k] for k in fields) + tuple(record.get(k, "") for k in
                                                  ("experiment_id", "cell_id", "experiment_phase"))
    return key + ((record["job_id"],) if with_job else ())


def _pairs(records):
    indexed = defaultdict(dict)
    for record in records:
        key = _key(record, with_job=True)
        if record["group"] in indexed[key]:
            raise ValueError(f"duplicate group/job comparison identity: {key}")
        indexed[key][record["group"]] = record
    return indexed


def _compare(records):
    indexed = _pairs(records)
    output = []
    grouped = defaultdict(list)
    for key, pair in indexed.items():
        representative = pair.get("a", pair.get("b"))
        grouped[(key[:-1], representative["cohort"])].append(pair)
    for (key, cohort), pairs in sorted(grouped.items()):
        a, b, savings, agreements = [], [], [], []
        wrong_identity = 0
        for pair in pairs:
            if set(pair) != {"a", "b"}:
                continue
            left, right = pair["a"], pair["b"]
            fields = ["case_id", "purpose", "cohort", "input_tokens", "requested_output_tokens",
                      "prompt_sha256", "expected_token_ids", "experiment_sha256", "implementation_sha256"]
            if left.get("workload_sha256") is not None and right.get("workload_sha256") is not None:
                fields.append("workload_sha256")
            for field in fields:
                if left.get(field) != right.get(field):
                    wrong_identity += 1
                    break
            else:
                if left["ok"] and right["ok"]:
                    ta = left["token_times_s"][0] - left["scheduled_s"]
                    tb = right["token_times_s"][0] - right["scheduled_s"]
                    a.append(ta)
                    b.append(tb)
                    savings.append((ta - tb) * 1000)
                    agreements.append(left["token_ids"] == right["token_ids"])
        median_a = statistics.median(a) if a else None
        median_b = statistics.median(b) if b else None
        output.append({"variant_id": key[0], "repeat": key[1], "load_kind": key[2],
            "load_level": key[3], "experiment_id": key[4], "cell_id": key[5],
            "experiment_phase": key[6], "cohort": cohort,
            "planned_pairs": len(pairs), "paired_attempts": sum(set(p) == {"a", "b"} for p in pairs),
            "unpaired_jobs": sum(set(p) != {"a", "b"} for p in pairs),
            "mismatched_job_identity": wrong_identity, "successful_pairs": len(a),
            "failed_or_unpaired_jobs": len(pairs) - len(a),
            "a_ttft_p50_ms": median_a * 1000 if median_a is not None else None,
            "b_ttft_p50_ms": median_b * 1000 if median_b is not None else None,
            "ttft_reduction_pct": 100 * (1 - median_b / median_a) if median_a else None,
            "paired_median_saved_ms": statistics.median(savings) if savings else None,
            "greedy_equal_successful_pairs": sum(agreements),
            "greedy_agreement_successful_pairs": statistics.mean(agreements) if agreements else None,
            "scope": "fixed job IDs across system runs; successful-pair latency, no independent-run confidence claim"})
    return output


def _quality(records):
    groups = defaultdict(list)
    for record in records:
        if record["purpose"] == "quality":
            groups[(record["group"], record["variant_id"])].append(record)
    output = []
    for (group, variant), rows in sorted(groups.items()):
        labelled = [r for r in rows if r.get("expected_token_ids")]
        correct = sum(r["ok"] and r["token_ids"][:len(r["expected_token_ids"])]
                      == r["expected_token_ids"] for r in labelled)
        output.append({"group": group, "variant_id": variant, "attempted_quality_requests": len(rows),
            "labelled_requests": len(labelled), "missing_label_requests": len(rows) - len(labelled),
            "unique_labelled_cases": len({r["case_id"] for r in labelled}),
            "correct_requests": correct, "task_accuracy": correct / len(labelled) if labelled else None,
            "evaluation": "expected_token_ids exact prefix; failed labelled requests count incorrect",
            "teacher_forcing_logits": "NOT_MEASURED_BY_SYSTEM_CLIENT"})
    return output


def _r1_result(records):
    references = {}
    for record in records:
        if record["phase"] == "r1_reference" and record.get("request_id"):
            if record["request_id"] in references:
                raise ValueError("duplicate r=1 reference request_id")
            references[record["request_id"]] = record
    records = [record for record in records if record["phase"] == "r1_gate"]
    comparisons = []
    incomplete = unequal = 0
    for record in records:
        reference = record.get("reference_token_ids")
        reference_valid = (isinstance(reference, list)
            and len(reference) == record["requested_output_tokens"]
            and all(type(token) is int and token >= 0 for token in reference))
        actual_reference = references.get(record.get("reference_request_id"))
        audited_reference = (actual_reference is not None and actual_reference["group"] == "b"
            and actual_reference["ok"] and actual_reference.get("ratio") is None
            and (_actual_exact(actual_reference) or _actual_full_reference(actual_reference))
            and all(actual_reference.get(key) == record.get(key) for key in
                ("case_id", "prompt_sha256", "input_tokens", "requested_output_tokens"))
            and actual_reference["token_ids"] == reference)
        actual_path = (_actual_recompute(record)
            or record.get("expected_matched_tokens", 0) == 0 and _actual_exact(record))
        complete = (record["group"] == "b" and _number(record.get("ratio")) and record["ratio"] == 1
                    and record["ok"] and reference_valid and audited_reference and actual_path)
        equal = complete and record["token_ids"] == reference and record.get("r1_equal") is True
        incomplete += not complete
        unequal += complete and not equal
        comparisons.append({"case_id": record["case_id"], "job_id": record["job_id"],
            "check_layer": record.get("check_layer"), "prompt_sha256": record["prompt_sha256"],
            "requested_output_tokens": record["requested_output_tokens"],
            "reference_present": reference_valid,
            "reference_request_id": record.get("reference_request_id"),
            "reference_record_verified": bool(audited_reference), "actual_path_verified": actual_path,
            "completed": bool(complete), "r1_equal": bool(equal),
            "actual_v2": record.get("metadata", {}).get("handoff_version") == 2})
    passed = bool(records) and incomplete == unequal == 0
    return {"status": "PASS" if passed else "FAIL" if records else "NOT_RUN",
        "attempted_records": len(records), "comparisons": comparisons,
        "incomplete_or_mismatched_jobs": incomplete, "unequal_successful_pairs": unequal,
        "meaning": "r=1 versus the same P/D system's later accurate reference; no A/B greedy equality requirement; not approximate task quality"}


def _gate(records, comparisons, quality, r1, policy, *, audited_records=()):
    if policy is None:
        return {"status": "UNASSESSED", "reason": "no predeclared system quality/benefit policy",
                "promotion_authorized": False}
    _validate_policy(policy)
    audit_reasons = set()
    for record in audited_records:
        if not record.get("_run_manifest_checked"):
            continue
        status = record.get("_run_status")
        if status not in ("COMPLETE", "REQUEST_FAILURES"):
            audit_reasons.add(f"{record['group']}: input run status {status or 'UNAVAILABLE'} cannot pass system acceptance")
        if record["group"] == "b":
            observation = record.get("_run_observation_status", "UNAVAILABLE")
            if observation != "VALID":
                audit_reasons.add(f"b: input run observations {observation} cannot complete GPU system acceptance")
    if audit_reasons:
        return {"status": "FAIL", "reasons": sorted(audit_reasons), "promotion_authorized": False,
                "scope": "audited run completion and actual P/D observation validity"}
    digest = policy_sha256(policy)
    if not records or any(record.get("policy_sha256") != digest
            or record.get("_policy_manifest_checked")
            and record.get("_policy_manifest_sha256") != digest for record in records):
        return {"status": "UNASSESSED", "reason": "policy_not_predeclared",
                "policy_sha256": digest, "promotion_authorized": False,
                "meaning": "policy must match every measured run's frozen startup declaration"}
    reasons = []
    if r1["status"] != "PASS":
        reasons.append("r=1 system consistency missing or failed")
    quality_index = {(row["group"], row["variant_id"]): row for row in quality}
    for variant in policy["required_variant_ids"]:
        selected = [r for r in records if r["variant_id"] == variant]
        if any(row["group"] == "b" and row.get("ratio") is not None
               and row.get("expected_matched_tokens", 0) > 0 and not _actual_recompute(row)
               for row in selected):
            reasons.append(f"{variant}: expected-hit requests did not execute actual selective recompute")
        r1_covered = {(row["case_id"], row["check_layer"], row["prompt_sha256"], row["requested_output_tokens"])
                      for row in r1["comparisons"] if row["completed"] and row["r1_equal"]}
        required_checks = {(row["case_id"], row.get("check_layer"), row["prompt_sha256"], row["requested_output_tokens"])
                           for row in selected if row["group"] == "b" and row.get("ratio") is not None}
        if not required_checks <= r1_covered:
            reasons.append(f"{variant}: r=1 evidence does not cover measured cases/check layers/prompts/output lengths")
        if any(row["unpaired_jobs"] or row["mismatched_job_identity"]
               for row in comparisons if row["variant_id"] == variant):
            reasons.append(f"{variant}: incomplete or mismatched cross-system workload")
        for group in ("a", "b"):
            group_rows = [r for r in selected if r["group"] == group]
            if not group_rows or statistics.mean(r["ok"] for r in group_rows) < policy["min_success_rate"]:
                reasons.append(f"{variant}/{group}: success-rate threshold missing or failed")
            q = quality_index.get((group, variant))
            if (q is None or q["missing_label_requests"]
                    or q["unique_labelled_cases"] < policy["min_quality_cases"]):
                reasons.append(f"{variant}/{group}: insufficient distinct labelled quality cases")
        qa, qb = (quality_index.get((group, variant)) for group in ("a", "b"))
        if qa and qb and qa["task_accuracy"] is not None and qb["task_accuracy"] is not None:
            if qa["task_accuracy"] < policy["min_baseline_task_accuracy"]:
                reasons.append(f"{variant}: baseline task accuracy below threshold")
            if qa["task_accuracy"] - qb["task_accuracy"] > policy["max_task_accuracy_drop"]:
                reasons.append(f"{variant}: task accuracy drop exceeded")
        else:
            reasons.append(f"{variant}: task accuracy unavailable")
        for required in policy["required_benefit_strata"]:
            rows = [row for row in comparisons if row["variant_id"] == variant
                    and all(row[key] == value for key, value in required.items())]
            scope = f"{variant}/{required['cohort']}/{required['load_kind']}/{required['load_level']}"
            if len({row["repeat"] for row in rows}) < policy["min_repeats"]:
                reasons.append(f"{scope}: insufficient repeats")
            if not rows or any(row["unpaired_jobs"] or row["mismatched_job_identity"]
                    or row["ttft_reduction_pct"] is None
                    or row["ttft_reduction_pct"] <= policy["min_ttft_reduction_pct"] for row in rows):
                reasons.append(f"{scope}: repeated positive TTFT benefit not demonstrated")
    return {"status": "FAIL" if reasons else "CANDIDATE_PASS", "reasons": sorted(set(reasons)),
        "promotion_authorized": False,
        "scope": "declared system task-label/success/TTFT thresholds only; no automatic deployment or logits certification"}


def summarize(records, *, policy=None) -> dict:
    records = list(records)
    for record in records:
        _validate_record(record)
    measured = [r for r in records if r["phase"] == "measure"]
    groups = defaultdict(list)
    strata = defaultdict(list)
    for record in measured:
        groups[record["group"]].append(record)
        strata[(record["group"], *(record.get(k, "") for k in KEYS))].append(record)
    comparisons, quality = _compare(measured), _quality(measured)
    r1 = _r1_result(records)
    return {"schema_version": 1,
        "scope": "P5 system A/B; original E0/E1/E2 unchanged; whole-system differences cannot be attributed to DRAM alone",
        "record_count_all_phases": len(records),
        "phase_counts": dict(Counter(r["phase"] for r in records)),
        "measurement": _stats(measured),
        "by_group": {group: _stats(rows) for group, rows in sorted(groups.items())},
        "strata": [{"group": key[0], **dict(zip(KEYS, key[1:])), **_stats(rows)}
                   for key, rows in sorted(strata.items())],
        "comparisons": comparisons, "quality": quality, "r1_gate": r1,
        "diagnostics": summarize_diagnostics(records),
        "gate": _gate(measured, comparisons, quality, r1, policy, audited_records=records)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True,
                        help="JSONL files, or run directories containing samples.jsonl (legacy requests.jsonl accepted)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("refusing to overwrite output")
    records = []
    for path in args.inputs:
        if path.is_dir():
            path = path / ("samples.jsonl" if (path / "samples.jsonl").is_file() else "requests.jsonl")
        manifest_path = path.parent / "run.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        manifest_digest = manifest.get("policy_sha256", manifest.get("config", {}).get("policy_sha256"))
        report_path = path.parent / "report.json"
        run_report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        observation = run_report.get("observations", {})
        observation_status = observation.get("status", "UNAVAILABLE") if isinstance(observation, dict) else "INVALID"
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                # File records cannot self-certify that a threshold existed
                # before the run. Audit the separately written run manifest.
                record.update(_policy_manifest_checked=True, _policy_manifest_sha256=manifest_digest,
                    _run_manifest_checked=True, _run_status=run_report.get("status"),
                    _run_observation_status=observation_status)
                records.append(record)
    report = summarize(records, policy=load_system_policy(args.policy))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"{report['gate']['status']}: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
