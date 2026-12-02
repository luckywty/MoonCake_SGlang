"""Actual batch-row time is distinct from client lanes and active contexts."""

import pytest
from minisgl.disagg.decode_observation import DecodeObservation


def test_weighted_rows_busy_and_idle_have_explicit_window_denominators():
    now = [0.0]
    observation = DecodeObservation(clock=lambda: now[0])
    observation.record(1.0, 2.0, ("a", "b"), ("EXACT", "REQUEST_ONLY"))
    observation.record(3.0, 5.0, ("b",), ("REQUEST_ONLY",))
    now[0] = 10.0
    result = observation.snapshot()
    assert result["batch_count"] == 2 and result["max_batch_rows"] == 2
    assert result["forward_wall_ms"] == 3000
    assert result["row_forward_wall_ms"] == 4000
    assert result["mean_rows_during_forward"] == pytest.approx(4 / 3)
    assert result["time_weighted_rows"] == pytest.approx(0.4)
    assert result["non_decode_forward_fraction"] == pytest.approx(0.7)
    assert result["recent_batches"][0]["request_ids"] == ["a", "b"]


def test_bounded_history_keeps_cumulative_statistics_and_reset_clears_window():
    now = [0.0]
    observation = DecodeObservation(clock=lambda: now[0], max_events=2)
    for i in range(4):
        observation.record(i, i + 0.5, (str(i),), ("EXACT",))
    now[0] = 5
    result = observation.snapshot()
    assert result["batch_count"] == 4 and len(result["recent_batches"]) == 2
    observation.reset()
    now[0] = 6
    result = observation.snapshot()
    assert result["batch_count"] == 0 and result["window_wall_ms"] == 1000
    assert result["non_decode_forward_fraction"] == 1


def test_batch_that_spans_reset_counts_only_the_new_window_interval():
    now = [1.0]
    observation = DecodeObservation(clock=lambda: now[0])
    now[0] = 2
    observation.reset()
    observation.record(1.0, 3.0, ("a",), ("EXACT",))
    now[0] = 4
    assert observation.snapshot()["forward_wall_ms"] == 1000
