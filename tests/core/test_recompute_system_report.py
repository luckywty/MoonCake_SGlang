"""P5 denominators, independent runs, quality labels and predeclared gates."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import pytest

from tools.pd.bench_recompute.system_report import (
    load_system_policy, main, summarize, summarize_diagnostics,
)


def record(group="a", *, repeat=0, phase="measure", case_id="quality", job_id="job",
           ttft=None, ok=True):
    origin = repeat * 10.0
    ttft = (1.0 if group == "a" else .5) if ttft is None else ttft
    return {"group": group, "case_id": case_id, "job_id": job_id,
        "request_id": f"{group}-{repeat}-{phase}-{job_id}",
        "purpose": "quality", "cohort": "nonprefix", "phase": phase,
        "variant_id": "layer1-r0.15", "ratio": None if group == "a" else .15,
        "check_layer": None if group == "a" else 1,
        "repeat": repeat, "load_kind": "closed_loop", "load_level": "1",
        "offered_qps": None, "input_tokens": 512, "requested_output_tokens": 2,
        "prompt_sha256": "a" * 64, "scheduled_s": origin, "started_s": origin + .1,
        "finished_s": origin + ttft + .2,
        "token_ids": [7, 8] if ok else [7],
        "token_times_s": [origin + ttft, origin + ttft + .1] if ok else [origin + ttft],
        "ok": ok, "expected_token_ids": [7], "timings": {},
        "metadata": {"handoff_version": 1 if group == "a" else 2,
                     "cache_policy": "EXACT" if group == "a" else "REQUEST_ONLY"},
        "expected_matched_tokens": 256,
        "window_start_s": origin, "window_end_s": origin + 2,
        "phase_finished_s": origin + 2}


def policy_dict():
    return {"schema_version": 1, "min_repeats": 3, "min_quality_cases": 1,
        "min_baseline_task_accuracy": .5, "max_task_accuracy_drop": .0,
        "min_success_rate": 1.0, "min_ttft_reduction_pct": 5.0,
        "required_variant_ids": ["layer1-r0.15"],
        "required_benefit_strata": [
            {"cohort": "nonprefix", "load_kind": "closed_loop", "load_level": "1"}]}


def complete_records():
    rows = [record(group, repeat=repeat) for repeat in range(3) for group in ("a", "b")]
    gate = record("b", phase="r1_gate", job_id="gate")
    reference = record("b", phase="r1_reference", job_id="reference")
    reference.update(ratio=None, metadata={"handoff_version": 1, "cache_policy": "EXACT"})
    gate.update(ratio=1., reference_token_ids=[7, 8], r1_equal=True,
                reference_request_id=reference["request_id"])
    rows += [gate, reference]
    return rows


def declare(rows, policy):
    """Explicit simulated startup declaration, separate from gate invocation."""
    digest = getattr(policy, "sha256", None) or hashlib.sha256(json.dumps(
        policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    for row in rows:
        row["policy_sha256"] = digest
    return policy


def test_missing_policy_never_assesses_quality_or_promotes():
    report = summarize(complete_records())
    assert report["gate"]["status"] == "UNASSESSED"
    assert report["gate"]["promotion_authorized"] is False
    assert report["r1_gate"]["status"] == "PASS"
    assert report["phase_counts"] == {"measure": 6, "r1_gate": 1, "r1_reference": 1}
    assert report["measurement"]["attempted"] == 6
    assert "cannot be attributed to DRAM" in report["scope"]


def test_short_r1_trace_cannot_certify_a_longer_measured_decode():
    rows, policy = complete_records(), policy_dict()
    for row in rows:
        if row["phase"] in ("r1_gate", "r1_reference"):
            row["requested_output_tokens"] = 1
            row["token_ids"] = row["token_ids"][:1]
            row["token_times_s"] = row["token_times_s"][:1]
            if row["phase"] == "r1_gate":
                row["reference_token_ids"] = row["reference_token_ids"][:1]
    report = summarize(rows, policy=declare(rows, policy))
    assert report["r1_gate"]["status"] == "PASS"
    assert report["gate"]["status"] == "FAIL"
    assert any("output lengths" in reason for reason in report["gate"]["reasons"])


def test_failures_remain_in_quality_and_physical_token_denominators():
    good = record("b")
    failed = record("b", job_id="failed", ok=False)
    failed["error_type"] = "TimeoutError"
    report = summarize([good, failed])
    stats = report["by_group"]["b"]
    assert stats["attempted"] == 2 and stats["successful"] == 1
    assert stats["success_rate"] == .5
    assert stats["errors"] == {"TimeoutError": 1}
    assert stats["received_output_tokens_all_attempts"] == 3
    assert stats["successful_output_tokens"] == 2
    assert stats["output_tok_per_s_full_drain"] == pytest.approx(1.5)
    assert stats["output_tok_per_s_window"] == pytest.approx(1.5)
    assert stats["ttft_ms"]["samples"] == 1
    assert report["quality"][0]["task_accuracy"] == .5
    assert report["quality"][0]["unique_labelled_cases"] == 1


def test_planned_arrival_latency_differs_from_start_and_exposes_client_lag():
    row = record()
    row["started_s"] = .75
    stats = summarize([row])["measurement"]
    assert stats["ttft_ms"]["p50"] == 1000
    assert stats["ttft_from_start_ms"]["p50"] == 250
    assert stats["client_lag_ms"]["p50"] == 750
    assert stats["first_itl_ms"]["p50"] == pytest.approx(100)
    assert stats["tpot_ms"]["p50"] == pytest.approx(100)
    assert stats["itl_ms"]["max"] == pytest.approx(100)
    assert stats["e2e_ms"]["p50"] == 1200


def test_injection_window_and_full_drain_rates_use_different_spans():
    row = record()
    row.update(load_kind="poisson", load_level="2", offered_qps=2.,
        token_times_s=[1., 3.], finished_s=4., phase_finished_s=5.)
    stats = summarize([row])["measurement"]
    assert stats["window_output_tokens_all_attempts"] == 1
    assert stats["output_tok_per_s_window"] == .5
    assert stats["full_drain_wall_s"] == 5.
    assert stats["output_tok_per_s_full_drain"] == .4


def test_separate_runs_sum_phase_durations_instead_of_cross_clock_subtraction():
    a, b = record("a"), record("b", repeat=100)
    stats = summarize([a, b])["measurement"]
    assert stats["full_drain_wall_s"] == 4
    assert stats["window_wall_s"] == 4
    assert stats["output_tok_per_s_full_drain"] == 1


def test_missing_window_is_unknown_and_empty_metrics_are_null():
    row = record()
    del row["window_start_s"], row["window_end_s"], row["phase_finished_s"]
    report = summarize([row])
    assert report["measurement"]["output_tok_per_s_window"] is None
    empty = summarize([])
    assert empty["measurement"]["ttft_ms"]["p95"] is None
    assert empty["measurement"]["output_tok_per_s_full_drain"] is None
    assert empty["measurement"]["stages_ms"]["t_p_prefill"]["samples"] == 0
    assert empty["r1_gate"]["status"] == "NOT_RUN"
    json.dumps(empty, allow_nan=False)


def test_stage_times_remain_individual_spans_and_zero_is_not_missing():
    row = record("b")
    row["timings"] = {"t_p_prefill": 1.0, "t_p_d2h_commit": 0.0}
    stats = summarize([row])["measurement"]
    assert stats["stages_ms"]["t_p_prefill"]["p50"] == 1000
    assert stats["stages_ms"]["t_p_d2h_commit"]["p50"] == 0
    assert stats["stages_ms"]["t_d_step2"]["p50"] is None
    assert stats["actual_v2_requests"] == 1
    assert "not summed" in stats["stage_scope"]


def test_declared_policy_needs_labels_r1_and_positive_each_repeat(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy_dict()))
    rows, policy = complete_records(), load_system_policy(path)
    report = summarize(rows, policy=declare(rows, policy))
    assert report["gate"]["status"] == "CANDIDATE_PASS"
    assert report["gate"]["promotion_authorized"] is False
    assert report["quality"][0]["teacher_forcing_logits"] == "NOT_MEASURED_BY_SYSTEM_CLIENT"
    assert [c["ttft_reduction_pct"] for c in report["comparisons"]] == [50, 50, 50]


def test_r1_uses_same_pd_reference_and_diagnostic_is_excluded():
    rows = complete_records()
    for row in rows:
        if row["group"] == "a":
            row["token_ids"] = [99, 8]
    diagnostic = record("b", phase="diagnostic", job_id="profile")
    diagnostic["ok"] = False
    rows.append(diagnostic)
    report = summarize(rows)
    assert report["r1_gate"]["status"] == "PASS"
    assert report["comparisons"][0]["greedy_agreement_successful_pairs"] == 0
    assert report["measurement"]["attempted"] == 6
    assert report["measurement"]["failed"] == 0


@pytest.mark.parametrize("fault", ["missing_reference", "wrong_reference", "wrong_layer", "wrong_ratio",
                                  "boolean_ratio", "wrong_prompt"])
def test_r1_reference_requires_actual_matching_evidence(fault):
    rows = complete_records()
    gate = next(r for r in rows if r["phase"] == "r1_gate")
    if fault == "missing_reference":
        del gate["reference_token_ids"]
    elif fault == "wrong_reference":
        gate["reference_token_ids"] = [99, 8]
    elif fault == "wrong_layer":
        gate["check_layer"] = 2
    elif fault == "wrong_ratio":
        gate["ratio"] = .15
    elif fault == "boolean_ratio":
        gate["ratio"] = True
    else:
        gate["prompt_sha256"] = "f" * 64
    policy = policy_dict()
    assert summarize(rows, policy=declare(rows, policy))["gate"]["status"] == "FAIL"


@pytest.mark.parametrize("fault", ["missing_record", "reference_failed", "wrong_case", "wrong_prompt",
    "wrong_output_length", "wrong_cache_policy", "wrong_handoff_version", "reference_is_selective"])
def test_r1_requires_the_referenced_actual_accurate_request(fault):
    rows = complete_records()
    gate = next(row for row in rows if row["phase"] == "r1_gate")
    reference = next(row for row in rows if row["phase"] == "r1_reference")
    if fault == "missing_record":
        gate["reference_request_id"] = "does-not-exist"
    elif fault == "reference_failed":
        reference["ok"] = False
    elif fault == "wrong_case":
        reference["case_id"] = "different"
    elif fault == "wrong_prompt":
        reference["prompt_sha256"] = "b" * 64
    elif fault == "wrong_output_length":
        reference["requested_output_tokens"] = 1
        reference["token_ids"], reference["token_times_s"] = [7], [.5]
    elif fault == "wrong_cache_policy":
        reference["metadata"]["cache_policy"] = "REQUEST_ONLY"
    elif fault == "wrong_handoff_version":
        reference["metadata"]["handoff_version"] = 2
    else:
        reference["ratio"] = .15
    report = summarize(rows, policy=declare(rows, policy_dict()))
    assert report["r1_gate"]["status"] == "FAIL"
    assert report["gate"]["status"] == "FAIL"


def test_duplicate_r1_reference_request_ids_are_rejected():
    rows = complete_records()
    rows.append(deepcopy(rows[-1]))
    with pytest.raises(ValueError, match="duplicate r=1"):
        summarize(rows)


def test_expected_hit_fallback_cannot_claim_actual_selective_gate():
    rows = complete_records()
    rows[1]["metadata"] = {"handoff_version": 1, "cache_policy": "EXACT"}
    report = summarize(rows, policy=declare(rows, policy_dict()))
    stats = report["by_group"]["b"]
    assert stats["requested_recompute_requests"] == 3
    assert stats["actual_recompute_requests"] == 2
    assert stats["accurate_fallback_requests"] == 1
    assert stats["fallback_rate"] == pytest.approx(1 / 3)
    assert stats["actual_recompute_rate"] == pytest.approx(2 / 3)
    assert stats["expected_hit_fallback_requests"] == 1
    assert report["gate"]["status"] == "FAIL"
    assert any("actual selective" in reason for reason in report["gate"]["reasons"])


def test_legitimate_zero_hit_fallback_is_reported_without_becoming_recompute():
    rows = complete_records()
    for row in rows:
        if row["group"] == "b":
            row["expected_matched_tokens"] = 0
            row["metadata"] = {"handoff_version": 1, "cache_policy": "EXACT"}
    report = summarize(rows, policy=declare(rows, policy_dict()))
    assert report["by_group"]["b"]["fallback_rate"] == 1
    assert report["by_group"]["b"]["actual_recompute_requests"] == 0
    assert report["r1_gate"]["status"] == "PASS"
    assert report["gate"]["status"] == "CANDIDATE_PASS"


def test_policy_given_after_measurements_remains_unassessed():
    report = summarize(complete_records(), policy=policy_dict())
    assert report["gate"]["status"] == "UNASSESSED"
    assert report["gate"]["reason"] == "policy_not_predeclared"
    assert report["gate"]["promotion_authorized"] is False


def test_changed_policy_hash_cannot_retroactively_assess_run():
    rows, policy = complete_records(), policy_dict()
    declare(rows, policy)
    policy["min_ttft_reduction_pct"] = 0
    report = summarize(rows, policy=policy)
    assert report["gate"]["status"] == "UNASSESSED"
    assert report["gate"]["reason"] == "policy_not_predeclared"


def test_loaded_policy_cannot_keep_old_hash_after_value_mutation(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy_dict(), indent=2))
    rows, policy = complete_records(), load_system_policy(path)
    declare(rows, policy)
    policy["min_success_rate"] = .5
    with pytest.raises(ValueError, match="changed after loading"):
        summarize(rows, policy=policy)


@pytest.mark.parametrize("manifest", ["matching", "missing", "wrong"])
def test_offline_policy_requires_matching_run_manifest_hash(tmp_path, manifest):
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy_dict(), indent=2))
    rows, policy = complete_records(), load_system_policy(policy_path)
    declare(rows, policy)
    run = tmp_path / "run"
    run.mkdir()
    (run / "requests.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    (run / "report.json").write_text(json.dumps({"status": "COMPLETE", "observations": {"status": "VALID"}}))
    if manifest != "missing":
        (run / "run.json").write_text(json.dumps({"config": {
            "policy_sha256": policy.sha256 if manifest == "matching" else "f" * 64}}))
    output = tmp_path / "summary.json"
    assert main(["--inputs", str(run), "--output", str(output), "--policy", str(policy_path)]) == 0
    gate = json.loads(output.read_text())["gate"]
    assert gate["status"] == ("CANDIDATE_PASS" if manifest == "matching" else "UNASSESSED")
    if manifest != "matching":
        assert gate["reason"] == "policy_not_predeclared"


@pytest.mark.parametrize("status", ["ERROR", "CANCELLED", "RUNNING", None])
def test_offline_policy_cannot_pass_incomplete_run_artifacts(tmp_path, status):
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy_dict()))
    rows, policy = complete_records(), load_system_policy(policy_path)
    declare(rows, policy)
    run = tmp_path / "run"
    run.mkdir()
    (run / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    (run / "run.json").write_text(json.dumps({"policy_sha256": policy.sha256}))
    if status is not None:
        (run / "report.json").write_text(json.dumps({"status": status, "observations": {"status": "VALID"}}))
    output = tmp_path / "summary.json"
    assert main(["--inputs", str(run), "--output", str(output), "--policy", str(policy_path)]) == 0
    report = json.loads(output.read_text())
    assert report["gate"]["status"] == "FAIL"
    assert report["measurement"]["attempted"] == 6
    assert any("run status" in reason for reason in report["gate"]["reasons"])


@pytest.mark.parametrize("observation", ["INVALID", "UNAVAILABLE", None])
def test_offline_policy_cannot_pass_missing_or_invalid_b_observations(tmp_path, observation):
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy_dict()))
    rows, policy = complete_records(), load_system_policy(policy_path)
    declare(rows, policy)
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    (tmp_path / "run.json").write_text(json.dumps({"policy_sha256": policy.sha256}))
    run_report = {"status": "COMPLETE"}
    if observation is not None:
        run_report["observations"] = {"status": observation}
    (tmp_path / "report.json").write_text(json.dumps(run_report))
    output = tmp_path / "summary.json"
    assert main(["--inputs", str(tmp_path), "--output", str(output), "--policy", str(policy_path)]) == 0
    report = json.loads(output.read_text())
    assert report["gate"]["status"] == "FAIL"
    assert any("observations" in reason for reason in report["gate"]["reasons"])


def test_no_policy_keeps_partial_failed_run_metrics_unassessed(tmp_path):
    rows = complete_records()
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    (tmp_path / "report.json").write_text(json.dumps({"status": "ERROR", "observations": {"status": "INVALID"}}))
    output = tmp_path / "summary.json"
    assert main(["--inputs", str(tmp_path), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["gate"]["status"] == "UNASSESSED"
    assert report["measurement"]["attempted"] == 6


def test_observation_audit_applies_to_r1_artifact_even_without_measurements():
    rows, policy = complete_records(), policy_dict()
    declare(rows, policy)
    for row in rows:
        if row["phase"] == "r1_gate":
            row.update(_run_manifest_checked=True, _run_status="ERROR", _run_observation_status="INVALID")
    report = summarize(rows, policy=policy)
    assert report["r1_gate"]["status"] == "PASS"
    assert report["gate"]["status"] == "FAIL"


def test_workload_identity_includes_sources_when_both_hashes_provided():
    rows, policy = complete_records(), policy_dict()
    for row in rows:
        row["workload_sha256"] = "a" * 64
    rows[1]["workload_sha256"] = "b" * 64
    report = summarize(rows, policy=declare(rows, policy))
    assert report["comparisons"][0]["mismatched_job_identity"] == 1
    assert report["gate"]["status"] == "FAIL"


def test_legacy_missing_workload_hash_does_not_invent_a_mismatch():
    rows = complete_records()
    rows[0]["workload_sha256"] = "a" * 64
    assert summarize(rows)["comparisons"][0]["mismatched_job_identity"] == 0


@pytest.mark.parametrize("fault", ["no_labels", "few_unique", "r1_missing", "r1_wrong",
    "slow_repeat", "missing_variant", "few_repeats", "baseline_wrong", "approx_wrong",
    "one_failed", "missing_pair", "wrong_prompt", "wrong_label"])
def test_gate_cannot_hide_missing_or_adverse_evidence(fault):
    rows, policy = complete_records(), policy_dict()
    if fault == "no_labels":
        for row in rows:
            row["purpose"], row["expected_token_ids"] = "synthetic", []
    elif fault == "few_unique":
        policy["min_quality_cases"] = 2
    elif fault == "r1_missing":
        rows = [r for r in rows if r["phase"] != "r1_gate"]
    elif fault == "r1_wrong":
        rows[-2]["token_ids"] = [99, 8]
    elif fault == "slow_repeat":
        rows[5]["token_times_s"] = [21.5, 21.6]
        rows[5]["finished_s"] = 21.7
    elif fault == "missing_variant":
        policy["required_variant_ids"].append("layer2-r0.3")
    elif fault == "few_repeats":
        rows = [r for r in rows if r["repeat"] != 2]
    elif fault == "baseline_wrong":
        for row in rows:
            if row["group"] == "a" and row["phase"] == "measure":
                row["token_ids"] = [99, 8]
    elif fault == "approx_wrong":
        rows[1]["token_ids"] = [99, 8]
    elif fault == "one_failed":
        rows[1]["ok"] = False
    elif fault == "missing_pair":
        del rows[1]
    elif fault == "wrong_prompt":
        rows[1]["prompt_sha256"] = "f" * 64
    else:
        rows[1]["expected_token_ids"] = [8]
    report = summarize(rows, policy=declare(rows, policy))
    assert report["gate"]["status"] == "FAIL"
    assert report["gate"]["reasons"]


def test_overload_and_unequal_success_sets_are_visible_without_cherry_picking():
    rows = [record("a"), record("b", ok=False),
            record("a", job_id="second"), record("b", job_id="second", ttft=.2)]
    report = summarize(rows)
    comparison = report["comparisons"][0]
    assert comparison["paired_attempts"] == 2
    assert comparison["successful_pairs"] == 1
    assert comparison["failed_or_unpaired_jobs"] == 1
    assert report["by_group"]["b"]["success_rate"] == .5
    assert comparison["ttft_reduction_pct"] == 80


def test_repeats_and_case_cohorts_are_preserved_in_strata():
    rows = complete_records()
    report = summarize(rows)
    assert len(report["strata"]) == 6
    assert {s["repeat"] for s in report["strata"]} == {0, 1, 2}
    assert all(s["case_id"] == "quality" and s["cohort"] == "nonprefix"
               for s in report["strata"])
    assert report["quality"][0]["labelled_requests"] == 3
    assert report["quality"][0]["unique_labelled_cases"] == 1


@pytest.mark.parametrize("fault", ["nan", "boolean", "negative", "extra", "empty", "duplicate"])
def test_policy_rejects_ambiguous_thresholds(tmp_path, fault):
    policy = policy_dict()
    if fault == "nan":
        policy["min_ttft_reduction_pct"] = float("nan")
    elif fault == "boolean":
        policy["min_repeats"] = True
    elif fault == "negative":
        policy["max_task_accuracy_drop"] = -1
    elif fault == "extra":
        policy["ignore_failures"] = True
    elif fault == "empty":
        policy["required_variant_ids"] = []
    else:
        policy["required_benefit_strata"] *= 2
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError):
        load_system_policy(path)


@pytest.mark.parametrize("fault", ["nan_time", "truncated_success", "unordered", "nan_stage",
    "unknown_stage", "inconsistent_window", "missing_hash", "duplicate_job"])
def test_corrupt_measurements_cannot_silently_enter_report(fault):
    rows = [record()]
    if fault == "nan_time":
        rows[0]["finished_s"] = float("nan")
    elif fault == "truncated_success":
        rows[0]["token_ids"].pop()
        rows[0]["token_times_s"].pop()
    elif fault == "unordered":
        rows[0]["token_times_s"].reverse()
    elif fault == "nan_stage":
        rows[0]["timings"] = {"t_p_prefill": float("nan")}
    elif fault == "unknown_stage":
        rows[0]["timings"] = {"t_new_unknown": 0.}
    elif fault == "inconsistent_window":
        other = deepcopy(rows[0])
        other["job_id"], other["window_end_s"] = "second", 3.
        rows.append(other)
    elif fault == "missing_hash":
        del rows[0]["prompt_sha256"]
    else:
        rows.append(deepcopy(rows[0]))
    with pytest.raises(ValueError):
        summarize(rows)


@pytest.mark.parametrize("filename", ["samples.jsonl", "requests.jsonl"])
def test_cli_combines_group_files_without_overwriting(tmp_path, capsys, filename):
    inputs = []
    for group in ("a", "b"):
        path = tmp_path / group
        path.mkdir()
        (path / filename).write_text("\n".join(json.dumps(r)
            for r in complete_records() if r["group"] == group))
        inputs.append(str(path))
    output = tmp_path / "report.json"
    argv = ["--inputs", *inputs, "--output", str(output)]
    assert main(argv) == 0
    report = json.loads(output.read_text())
    assert report["gate"]["status"] == "UNASSESSED" and report["r1_gate"]["status"] == "PASS"
    original = output.read_bytes()
    with pytest.raises(SystemExit):
        main(argv)
    assert output.read_bytes() == original
    assert "UNASSESSED" in capsys.readouterr().out


def test_cli_prefers_current_samples_over_legacy_requests(tmp_path):
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in complete_records()))
    (tmp_path / "requests.jsonl").write_text("this legacy file must not be read")
    output = tmp_path / "out.json"
    assert main(["--inputs", str(tmp_path), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["measurement"]["attempted"] == 6


def diagnostic(job="first", *, worker="p", sequence=1):
    row = record("b", phase="diagnostic", job_id=job)
    row["metadata"].update(p_worker_instance_id=worker, diagnostics={
        "version": 1, "metrics": {"matched_tokens": 256, "selected_tokens": 100,
            "ratio": .15, "batch_size": 2, "batch_sequence": sequence, "batch_tokens": 1024,
            "profile_enabled": 1, "gpu_lifetime_peak_allocated_bytes": 1024,
            "gpu_lifetime_peak_reserved_bytes": 2048},
        "timings": {"source_restore_ms": 20., "ready_wait_ms": 3.,
            "relocate_forward_sample_ms": 30., "gpu_early_layers_ms": 11.,
            "cpu_early_layers_ms": 4.}})
    return row


def test_diagnostic_batch_spans_are_deduplicated_and_formal_metrics_separate():
    first, second = diagnostic(), diagnostic("second")
    second["metadata"]["diagnostics"]["timings"]["source_restore_ms"] = 40.
    second["metadata"]["diagnostics"]["metrics"]["gpu_lifetime_peak_allocated_bytes"] = 4096
    report = summarize([record(), first, second])
    stats = report["diagnostics"]
    assert report["measurement"]["attempted"] == 1
    assert report["measurement"]["ttft_ms"]["samples"] == 1
    assert stats["request_count"] == 2 and stats["unique_batches"] == 1
    assert stats["actual_coverage"]["p50"] == .5
    assert stats["selected_input_fraction"]["p50"] == 100 / 512
    assert stats["requested_optional_ratio"]["p50"] == .15
    assert stats["batch_size_request_weighted"]["samples"] == 2
    assert stats["batch_size_batch_weighted"]["samples"] == 1
    assert stats["shared_batch_stage_ms"]["gpu_early_layers_ms"]["samples"] == 1
    assert stats["shared_batch_stage_ms"]["gpu_early_layers_ms"]["p50"] == 11.
    assert stats["request_stage_ms"]["source_restore_ms"]["samples"] == 2
    assert stats["request_stage_ms"]["source_restore_ms"]["p50"] == 30.
    assert stats["gpu_allocator_lifetime_peaks"] == [{"p_worker_instance_id": "p",
        "gpu_lifetime_peak_allocated_bytes": 4096, "gpu_lifetime_peak_reserved_bytes": 2048}]


def test_diagnostic_batch_identity_includes_worker_instance():
    stats = summarize_diagnostics([diagnostic(worker="p-old"), diagnostic("other", worker="p-new")])
    assert stats["unique_batches"] == 2
    assert stats["shared_batch_stage_ms"]["gpu_early_layers_ms"]["samples"] == 2
    assert len(stats["gpu_allocator_lifetime_peaks"]) == 2


def test_unidentified_batch_is_not_counted_as_an_independent_gpu_span():
    row = diagnostic()
    del row["metadata"]["p_worker_instance_id"]
    stats = summarize_diagnostics([row])
    assert stats["unique_batches"] == 0 and stats["batch_identity_missing_requests"] == 1
    assert stats["shared_batch_stage_ms"] == {}
    assert stats["request_stage_ms"]["ready_wait_ms"]["p50"] == 3.


@pytest.mark.parametrize("fault", ["conflicting_batch", "future_coverage", "nonfinite_span",
                                  "negative_peak", "formal_profile"])
def test_invalid_or_misclassified_diagnostics_are_rejected(fault):
    rows = [diagnostic(), diagnostic("second")]
    if fault == "conflicting_batch":
        rows[1]["metadata"]["diagnostics"]["timings"]["gpu_early_layers_ms"] = 99
    elif fault == "future_coverage":
        rows[0]["metadata"]["diagnostics"]["metrics"]["matched_tokens"] = 513
    elif fault == "nonfinite_span":
        rows[0]["metadata"]["diagnostics"]["timings"]["gpu_early_layers_ms"] = float("nan")
    elif fault == "negative_peak":
        rows[0]["metadata"]["diagnostics"]["metrics"]["gpu_lifetime_peak_allocated_bytes"] = -1
    else:
        rows[0]["phase"] = "measure"
    with pytest.raises(ValueError):
        summarize(rows)
