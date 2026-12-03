"""P5 observations from sampled health and the D service's cumulative window.

Decode spans are service wall time, not CUDA kernel time. Their complement
includes control, transfer and installation work, not physical GPU idle time.
Recent batch histories are bounded; absent events are counted, never inferred.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _health(value):
    if not isinstance(value, dict):
        return None
    state = value.get("health", value)
    return state if isinstance(state, dict) else None


def _directory(state):
    value = state.get("directory") if state else None
    return value if isinstance(value, dict) else {}


def summarize_observations(health_records, records, *, window_start=None, final_health=None):
    """Summarize a reset observation window without claiming an entire GPU trace.

    ``window_start`` and ``final_health`` accept health objects or saved rows.
    A supplied window start must occur in the sampled rows (or carry client_s)
    to exclude pre-reset warmfill snapshots unambiguously. Cumulative Decode
    values retain D's reset-window denominator, not a fabricated client clock.
    """
    rows = list(health_records)
    errors = sum(isinstance(row, dict) and "error" in row for row in rows)
    malformed = sum(not isinstance(row, dict) or "health" not in row and "error" not in row
                    for row in rows)
    states = [row["health"] for row in rows
              if isinstance(row, dict) and isinstance(row.get("health"), dict)]
    start, final = _health(window_start), _health(final_health)
    reasons = []
    if start is not None:
        anchors = [i for i, state in enumerate(states) if state is start or state == start]
        if anchors:
            states = states[anchors[-1]:]
        elif isinstance(window_start, dict) and _number(window_start.get("client_s")):
            states = [row["health"] for row in rows if isinstance(row, dict)
                      and isinstance(row.get("health"), dict)
                      and _number(row.get("client_s"))
                      and row["client_s"] >= window_start["client_s"]]
            states.insert(0, start)
        else:
            reasons.append("window-start snapshot was not found; trace alignment is unknown")
            states.insert(0, start)
    if final is not None and (not states or final is not states[-1] and final != states[-1]):
        states.append(final)
    if start is None and states:
        start = states[0]
    if final is None and states:
        final = states[-1]

    identities = defaultdict(set)
    decode_samples = []
    for state in states:
        workers = state.get("workers", [])
        if not isinstance(workers, list):
            reasons.append("malformed Worker health list")
            continue
        for worker in workers:
            if not isinstance(worker, dict):
                continue
            role, instance = worker.get("role"), worker.get("instance_id")
            if role in ("prefill", "decode") and isinstance(instance, str) and instance:
                identities[role].add(instance)
            if role == "decode" and isinstance(worker.get("decode_observation"), dict):
                decode_samples.append((instance, worker["decode_observation"]))
    if any(len(values) > 1 for values in identities.values()):
        reasons.append("Worker instance changed during the observation window")

    events, previous, last = {}, None, None
    required = ("window_wall_ms", "batch_count", "max_batch_rows", "forward_wall_ms",
                "row_forward_wall_ms", "mean_rows_during_forward", "time_weighted_rows",
                "non_decode_forward_fraction")
    for instance, snapshot in decode_samples:
        if not isinstance(instance, str) or not instance:
            reasons.append("D instance_id is missing")
        if (snapshot.get("version") != 1 or any(not _number(snapshot.get(key)) for key in required)
                or type(snapshot.get("batch_count")) is not int
                or type(snapshot.get("max_batch_rows")) is not int
                or snapshot.get("non_decode_forward_fraction", 2) > 1):
            reasons.append("invalid cumulative D observation")
            continue
        if previous is not None and any(snapshot[key] < previous[key] for key in
                ("window_wall_ms", "batch_count", "forward_wall_ms", "row_forward_wall_ms")):
            reasons.append("D observation window reset or cumulative counters decreased")
        previous, last = snapshot, snapshot
        recent = snapshot.get("recent_batches")
        if not isinstance(recent, list):
            reasons.append("missing bounded D batch history")
            continue
        for event in recent:
            if (not isinstance(event, dict) or type(event.get("sequence")) is not int
                    or not 1 <= event["sequence"] <= snapshot["batch_count"]
                    or type(event.get("rows")) is not int or event["rows"] < 1
                    or not _number(event.get("start_ms")) or not _number(event.get("duration_ms"))
                    or not isinstance(event.get("request_ids"), list)
                    or len(event["request_ids"]) != event["rows"]
                    or any(not isinstance(rid, str) or not rid for rid in event["request_ids"])):
                reasons.append("invalid recent D batch event")
                continue
            key = (instance, event["sequence"])
            if key in events and events[key] != event:
                reasons.append("same D instance/sequence has conflicting batch contents")
            events[key] = dict(event)

    directory_reasons = []
    directory = {"status": "UNAVAILABLE", "peak_scope": "sampled health only; not true peaks"}
    for field in ("fragment_source_reserved_pages", "handoff_reserved_pages", "temporary_pages"):
        values = [_directory(state).get(field) for state in states]
        values = [value for value in values if _number(value)]
        directory[f"sampled_peak_{field}"] = max(values) if values else None
    for field in ("fragment_source_busy_count", "fragment_source_busy_wait_ms"):
        first, end = _directory(start).get(field), _directory(final).get(field)
        values = [_directory(state).get(field) for state in states]
        values = [value for value in values if _number(value)]
        if any(b < a for a, b in zip(values, values[1:])):
            directory_reasons.append(f"{field} decreased; reset/restart invalidates its difference")
        valid = _number(first) and _number(end) and end >= first and not directory_reasons
        directory[f"{field}_delta"] = end - first if valid else None
    if any(len(values) > 1 for values in identities.values()):
        directory_reasons.append("Worker restart makes directory window identity ambiguous")
    if directory_reasons:
        directory["status"] = "INVALID"
        for field in ("fragment_source_busy_count", "fragment_source_busy_wait_ms"):
            directory[f"{field}_delta"] = None
    elif any(value is not None for key, value in directory.items() if key.startswith("sampled_peak_")):
        directory["status"] = "VALID"
    directory["reasons"] = list(dict.fromkeys(directory_reasons))

    reasons = list(dict.fromkeys(reasons))
    decode = {"status": "INVALID" if reasons else "VALID" if last is not None else "UNAVAILABLE",
        "reasons": reasons, "scope": "D service reset-window cumulative values",
        "timing_meaning": "service forward wall time; non-forward fraction is not physical GPU idle",
        "observed_history_scope": "deduplicated sampled recent_batches subset; no missing events inferred",
        "observed_events": len(events), "associated_subset": [],
        "cumulative_batch_count": None, "missing_batch_details": None,
        "observed_trace_complete": None}
    for key in required:
        decode[key] = last[key] if last is not None and not reasons else None
    if last is not None and not reasons:
        missing = last["batch_count"] - len(events)
        if missing < 0:
            decode.update(status="INVALID", reasons=["more unique events than cumulative batch_count"])
        else:
            decode.update(cumulative_batch_count=last["batch_count"], missing_batch_details=missing,
                          observed_trace_complete=missing == 0)
            classes, conflicts = {}, set()
            for record in records:
                rid = record.get("request_id")
                if not isinstance(rid, str) or not rid:
                    continue
                classification = (record.get("case_id"), record.get("cohort"), record.get("purpose"))
                if rid in classes and classes[rid] != classification:
                    conflicts.add(rid)
                classes[rid] = classification
            duration = sum(event["duration_ms"] for event in events.values())
            groups, unknown_ids = defaultdict(lambda: [0, 0.0, 0]), set()
            for event in events.values():
                counts = Counter(classes.get(rid) if rid not in conflicts else None
                                 for rid in event["request_ids"])
                unknown_ids.update(rid for rid in event["request_ids"] if rid not in classes or rid in conflicts)
                for classification, count in counts.items():
                    row = groups[classification]
                    row[0] += count
                    row[1] += count * event["duration_ms"]
                    row[2] += 1
            for classification, (row_visits, row_ms, batch_visits) in sorted(groups.items(), key=lambda x: str(x[0])):
                case, cohort, purpose = classification if classification is not None else (None, None, None)
                decode["associated_subset"].append({"case_id": case, "cohort": cohort, "purpose": purpose,
                    "observed_row_visits": row_visits, "observed_batches": batch_visits,
                    "observed_row_forward_wall_ms": row_ms,
                    "mean_rows_during_observed_forward": row_ms / duration if duration else None})
            decode.update(observed_forward_wall_ms=duration,
                association_scope="observed events only; denominator is total observed forward wall time",
                unknown_request_ids=len(unknown_ids), conflicting_record_request_ids=len(conflicts))
    return {"schema_version": 1,
        "status": "INVALID" if decode["status"] == "INVALID" or directory["status"] == "INVALID"
                  else "VALID" if decode["status"] == "VALID" or directory["status"] == "VALID"
                  else "UNAVAILABLE",
        "health_samples": len(states), "health_errors": errors, "malformed_health_rows": malformed,
        "decode": decode, "directory": directory}
