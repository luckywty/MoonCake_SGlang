"""Pure data observations preserve bounded-history and sampled-peak limits."""

from copy import deepcopy

import pytest
from tools.pd.bench_recompute.system_observation import summarize_observations


def event(sequence, request_ids=("a",), duration=10.0):
    return {"sequence": sequence, "rows": len(request_ids), "start_ms": sequence * 10,
            "duration_ms": duration, "request_ids": list(request_ids),
            "cache_policies": ["EXACT"] * len(request_ids)}


def state(count, events=(), *, instance="d", wall=100.0, busy=0, wait=0, source=0, temp=0):
    observation = {"version": 1, "window_wall_ms": wall, "batch_count": count,
        "max_batch_rows": 2 if count else 0, "forward_wall_ms": count * 10,
        "row_forward_wall_ms": count * 20, "mean_rows_during_forward": 2.0 if count else 0.0,
        "time_weighted_rows": count * 20 / wall if wall else 0.0,
        "non_decode_forward_fraction": 1 - count * 10 / wall if wall else 0.0,
        "recent_batches": list(events)}
    return {"workers": [{"role": "prefill", "instance_id": "p"},
                        {"role": "decode", "instance_id": instance, "decode_observation": observation}],
        "directory": {"fragment_source_busy_count": busy, "fragment_source_busy_wait_ms": wait,
            "fragment_source_reserved_pages": source, "handoff_reserved_pages": 7, "temporary_pages": temp}}


def row(state, t=0):
    return {"client_s": t, "health": state}


def test_deque_truncation_counts_missing_details_without_filling_them():
    start = state(0)
    final = state(100, [event(i, duration=1) for i in range(37, 101)], wall=2000)
    result = summarize_observations([row(start), row(final, 1)], [], window_start=start, final_health=final)
    decode = result["decode"]
    assert decode["status"] == "VALID" and decode["cumulative_batch_count"] == 100
    assert decode["observed_events"] == 64 and decode["missing_batch_details"] == 36
    assert decode["observed_trace_complete"] is False
    assert decode["mean_rows_during_forward"] == 2
    assert "not physical GPU idle" in decode["timing_meaning"]


def test_deduplicates_recent_events_and_links_only_observed_subset():
    first = state(1, [event(1, ("a", "b"))], wall=100)
    final = state(2, [event(1, ("a", "b")), event(2, ("b",), duration=20)], wall=200)
    records = [{"request_id": "a", "case_id": "qa", "cohort": "highhit", "purpose": "quality"},
               {"request_id": "b", "case_id": "qb", "cohort": "nohit", "purpose": "synthetic"}]
    result = summarize_observations([row(first), row(first, .1), row(final, .2)], records)
    decode = result["decode"]
    assert decode["observed_events"] == 2 and decode["missing_batch_details"] == 0
    assert decode["observed_forward_wall_ms"] == 30
    by_case = {item["case_id"]: item for item in decode["associated_subset"]}
    assert by_case["qa"]["observed_row_forward_wall_ms"] == 10
    assert by_case["qb"]["observed_row_forward_wall_ms"] == 30
    assert by_case["qa"]["mean_rows_during_observed_forward"] == pytest.approx(1 / 3)
    assert decode["unknown_request_ids"] == 0


@pytest.mark.parametrize("fault", ["restart", "reset", "conflicting_sequence"])
def test_restart_reset_or_changed_sequence_is_invalid_not_silently_recomputed(fault):
    first = state(2, [event(2)], wall=100)
    final = state(3, [event(3)], wall=200)
    if fault == "restart":
        final["workers"][1]["instance_id"] = "replacement-d"
    elif fault == "reset":
        final = state(0, wall=1)
    else:
        final["workers"][1]["decode_observation"]["recent_batches"] = [event(2, ("different",))]
    result = summarize_observations([row(first), row(final, 1)], [])
    assert result["status"] == result["decode"]["status"] == "INVALID"
    assert result["decode"]["mean_rows_during_forward"] is None
    assert result["decode"]["associated_subset"] == []


def test_window_anchor_excludes_warmfill_reset_and_directory_differences_and_sampled_peaks():
    warmfill = state(9, [event(9)], wall=1000, busy=1, wait=5, source=99)
    start = state(0, wall=2, busy=2, wait=10)
    middle = state(1, [event(1)], wall=30, busy=3, wait=17, source=8, temp=4)
    final = state(2, [event(2)], wall=60, busy=5, wait=25, source=0, temp=0)
    samples = [row(warmfill), row(start, 1), {"client_s": 1.1, "error": "health timeout"},
               row(middle, 1.2), row(final, 1.3)]
    result = summarize_observations(samples, [], window_start=deepcopy(start), final_health=final)
    assert result["status"] == "VALID" and result["health_errors"] == 1
    directory = result["directory"]
    assert directory["fragment_source_busy_count_delta"] == 3
    assert directory["fragment_source_busy_wait_ms_delta"] == 15
    assert directory["sampled_peak_fragment_source_reserved_pages"] == 8
    assert directory["sampled_peak_temporary_pages"] == 4
    assert "not true peaks" in directory["peak_scope"]


def test_negative_source_counter_difference_is_invalid_and_not_reported_as_wait():
    start, final = state(0, busy=5, wait=50), state(0, wall=200, busy=2, wait=10)
    result = summarize_observations([row(start), row(final, 1)], [], window_start=start)
    assert result["status"] == result["directory"]["status"] == "INVALID"
    assert result["directory"]["fragment_source_busy_count_delta"] is None
    assert result["directory"]["fragment_source_busy_wait_ms_delta"] is None


def test_zero_qps_empty_trace_and_missing_health_have_distinct_validity():
    state_zero = state(0)
    result = summarize_observations([row(state_zero)], [], window_start=state_zero)
    assert result["decode"]["status"] == "VALID"
    assert result["decode"]["cumulative_batch_count"] == 0
    assert result["decode"]["observed_events"] == result["decode"]["missing_batch_details"] == 0
    missing = summarize_observations([{"client_s": 1, "error": "unreachable"}], [])
    assert missing["status"] == "UNAVAILABLE" and missing["health_errors"] == 1
    assert missing["decode"]["time_weighted_rows"] is None


def test_unlocatable_window_start_cannot_mingle_two_possible_windows():
    start, final = state(0, wall=10), state(1, [event(1)], wall=100)
    result = summarize_observations([row(final, 1)], [], window_start=start)
    assert result["decode"]["status"] == "INVALID"
    assert "alignment" in result["decode"]["reasons"][0]
