"""CPU fake SSE exercises real experiment scheduling/archives, never GPU claims."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from tools.pd.bench_ab.common import OFFICIAL_SHA
from tools.pd.bench_recompute import run_system
from tools.pd.bench_recompute.length_coverage import (
    RESOURCES, load_cell, make_bundle, write_bundle,
)
from tools.pd.bench_recompute.report_length_coverage import (
    build_report, gate_coverage, read_runs, render_html,
)
from tools.pd.bench_recompute.system_workload import available_target_starts


class Tokenizer:
    all_special_ids = [0]

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))


@pytest.fixture
def bundle(tmp_path):
    manifest, files = make_bundle(Tokenizer(), [1024], ["0", ".25"])
    return write_bundle(tmp_path / "inputs", manifest, files)


class HTTP:
    """Fake device labels are contract fixtures; no actual CUDA code is imported."""
    def __init__(self, source, *, group="b", mismatch=False, truncate=False):
        self.source, self.group = source, group
        self.mismatch, self.truncate = mismatch, truncate
        self.requests = []

    async def fetch(self, url, **kwargs):
        if self.group == "a":
            return {"status": "ready", "protocol": "bench-token-v1", "policy": "least-inflight",
                "backends": [{"group": "a", "source_sha": OFFICIAL_SHA, "tp_size": 1,
                    "cuda_graph": False, "overlap_scheduling": True, "active_requests": 0,
                    "requested_num_pages": 1024, "max_seq_len": 9216, "scheduler_pid": i + 100}
                    for i in range(2)]}
        workers = [{"role": role, "device": {"type": "cuda", "uuid": f"fake-{role}"},
            "instance_id": role, "active_requests": 0, "queued_requests": 0, "installing_requests": 0,
            "protected_tokens": 0, "free_rows": 16, "num_pages": 1024,
            "max_sequence_tokens": 9216, "transfer_mode": "shared_pool_handoff",
            "decode_radix_cache": True,
            "recompute_workspace_bytes": RESOURCES["workspace_mib"] * 1024**2 if role == "prefill" else 0,
            "recompute_batch_limits": {"max_batch_size": 4, "batch_tokens": 8192},
            "layout": {"page_size": 16}} for role in ("prefill", "decode")]
        directory = {key: 0 for key in ("readers", "active_handoffs", "handoff_reserved_pages", "temporary_pages",
            "fragment_source_reserved_pages", "fragment_source_refs", "active_fragment_grants", "staged_pages", "quarantined_pages")}
        directory.update(mode="shared_shm", ready_pages=512 if self.requests else 0,
            fragment_index={"enabled": True, "contents": 32 if self.requests else 0,
                            "query_truncations": 0, "invalidations": 0, "evictions": 0})
        return {"status": "ready", "protocol": "bench-recompute-system-v1", "workers": workers,
                "directory": directory, "max_seq_len": 9216}

    @asynccontextmanager
    async def transport(self, url, *, body, **kwargs):
        async def reset():
            return b'{"status":"decode_observation_reset"}'

        if url.endswith("/observations/reset"):
            yield SimpleNamespace(status=200, body=reset)
            return
        raw = json.loads(body)
        self.requests.append(raw)
        ids, count = raw["prompt_token_ids"], raw["max_tokens"]
        policy = raw.get("recompute_policy")
        full_reference = raw.get("force_full_prefill", False)
        hit = len(available_target_starts([self.source], ids)) * 256
        actual = policy is not None and hit > 0
        metrics = {"matched_tokens": hit, "selected_tokens": len(ids) if policy and policy["ratio"] == 1
            else len(ids) - hit + int(hit * .15), "batch_size": 1, "batch_sequence": len(self.requests)}
        if full_reference:
            metrics["accurate_full_prefill_tokens"] = len(ids)
        if self.mismatch and actual:
            metrics["matched_tokens"] -= 256
        metadata = {"version": 1, "handoff_version": 2 if actual or full_reference else 1,
            "cache_policy": "REQUEST_ONLY" if actual or full_reference else "EXACT", "pd_timings": {},
            "diagnostics": {"version": 1, "metrics": metrics,
                **({"fallback_reason": "min_hit_tokens"} if policy and not actual else {})}}
        token = sum(ids) % 100
        frames = [{"request_id": raw["request_id"], "index": i, "token_id": token + i,
                   "finished": i + 1 == count} for i in range(count - int(self.truncate))]
        if self.group == "b":
            frames.append({"benchmark_metadata": metadata})
        data = b"".join(("data: " + json.dumps(frame) + "\n\n").encode() for frame in frames) + b"data: [DONE]\n\n"

        async def chunks():
            yield data
            await asyncio.sleep(0)

        yield SimpleNamespace(status=200, chunks=chunks,
                              headers={"x-bench-backend": str((len(self.requests) - 1) % 2)})


def run(bundle, output, *, group="b", strategy="selective", mode="measure", phase=None,
        cid="n1024-h256", mismatch=False, truncate=False):
    _, _, cell, formal, _ = load_cell(bundle, cid)
    http = HTTP(formal[0].source_token_ids, group=group, mismatch=mismatch, truncate=truncate)
    args = run_system.build_parser().parse_args(["--group", group, "--url", "http://fake",
        "--workload", str(bundle.parent / cell["formal"]["file"]), "--output-dir", str(output),
        "--experiment-manifest", str(bundle), "--cell-id", cid, "--mode", mode,
        "--experiment-phase", phase or mode, "--b-strategy", strategy, "--concurrency", "1",
        "--output-tokens", "64", "--health-interval", "0.01", *( ["--enable-recompute"] if group == "b" else [])])
    return asyncio.run(run_system.run_experiment(args, transport=http.transport, fetch=http.fetch)), http


def test_same_shape_held_out_and_accurate_not_counted_as_fallback(bundle, tmp_path):
    report, http = run(bundle, tmp_path / "exact", strategy="accurate", phase="mechanism")
    assert report["status"] == "COMPLETE", report
    assert report["length_coverage"]["status"] == "VALID"
    assert len(http.requests) == 1 + 8 + 16
    assert http.requests[0]["max_tokens"] == 2
    assert all(r["max_tokens"] == 64 and r["recompute_policy"] is None for r in http.requests[1:])
    metrics = report["summary"]["measurement"]
    assert metrics["requested_recompute_requests"] == metrics["accurate_fallback_requests"] == 0
    assert metrics["accurate_or_fallback_v1_requests"] == 16
    rows = [json.loads(line) for line in (tmp_path / "exact/samples.jsonl").read_text().splitlines()]
    warm = {r["prompt_sha256"] for r in rows if r["phase"] == "warmup"}
    formal = {r["prompt_sha256"] for r in rows if r["phase"] == "measure"}
    assert len(warm) == 8 and len(formal) == 16 and not warm & formal


def test_a_source_preparation_confirms_both_backends(bundle, tmp_path):
    report, http = run(bundle, tmp_path / "a", group="a")
    assert report["status"] == "COMPLETE", report
    assert report["source_preparation"]["backend_indices"] == [0, 1]
    assert len(http.requests) == 2 + 8 + 16
    assert all("recompute_policy" not in r for r in http.requests)


@pytest.mark.parametrize("mismatch", [False, True])
def test_actual_coverage_deviation_retained_and_flagged(bundle, tmp_path, mismatch):
    report, _ = run(bundle, tmp_path / "b", mismatch=mismatch)
    assert report["summary"]["measurement"]["attempted"] == 16
    assert report["length_coverage"]["status"] == ("CONTROLLED_COVERAGE_NOT_ACHIEVED" if mismatch else "VALID")
    assert report["summary"]["gate"]["status"] == "UNASSESSED"
    assert (tmp_path / "b/health.jsonl").is_file()


def test_r1_reference_last_and_archived_raw_evidence_covers_same_inputs(bundle, tmp_path):
    report, http = run(bundle, tmp_path / "gate", mode="r1_gate")
    assert report["summary"]["r1_gate"]["status"] == "PASS", report
    assert all(r["recompute_policy"] is None for r in http.requests[-16:])
    assert all(r.get("force_full_prefill") is True for r in http.requests[-16:])
    assert all("force_full_prefill" not in r for r in http.requests[:-16])
    runs = read_runs([tmp_path / "gate"], bundle)
    assert len(gate_coverage(runs)) == 16
    assert runs[0]["validity"]["status"] == "VALID"


def test_nohit_r1_reference_is_independent_of_cached_target_kv(bundle, tmp_path):
    report, http = run(bundle, tmp_path / "nohit-gate", mode="r1_gate", cid="n1024-h0")
    assert report["status"] == "COMPLETE", report
    assert report["summary"]["r1_gate"]["status"] == "PASS"
    runs = read_runs([tmp_path / "nohit-gate"], bundle)
    assert len(gate_coverage(runs)) == 16
    references = [r for r in runs[0]["rows"] if r["phase"] == "r1_reference"]
    assert len(references) == 16
    assert all(r["metadata"]["diagnostics"]["metrics"]["accurate_full_prefill_tokens"] == 1024
               for r in references)
    assert all(r["recompute_policy"] is None for r in http.requests[-16:])


def test_nohit_is_expected_fallback_with_zero_actual_coverage(bundle, tmp_path):
    report, _ = run(bundle, tmp_path / "nohit", cid="n1024-h0")
    assert report["status"] == "COMPLETE" and report["length_coverage"]["status"] == "VALID"
    assert report["summary"]["measurement"]["accurate_fallback_requests"] == 16


def test_report_keeps_bad_cells_and_missing_repeats_and_detects_tampering(bundle, tmp_path):
    run(bundle, tmp_path / "a", group="a")
    run(bundle, tmp_path / "b", mismatch=True)
    runs = read_runs([tmp_path / "a", tmp_path / "b"], bundle)
    report = build_report(bundle, runs)
    row = next(r for r in report["system_comparisons"] if r["cell_id"] == "n1024-h256" and r["phase"] == "measure" and r["repeat"] == 0)
    assert row["successful_pairs"] == 16 and row["controlled_coverage"] != "VALID"
    assert row["r1_status"] == "UNASSESSED" and report["quality_gate"] == "UNASSESSED"
    assert "coverage incomplete" in render_html(report)
    path = tmp_path / "a/workload.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="identity mismatch"):
        read_runs([tmp_path / "a"], bundle)


def test_failed_partial_outputs_remain_in_denominators(bundle, tmp_path):
    report, _ = run(bundle, tmp_path / "partial", truncate=True)
    # Source fill fails before any formal request; that failure remains archived.
    assert report["status"] == "ERROR"
    rows = [json.loads(line) for line in (tmp_path / "partial/samples.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and not rows[0]["ok"] and len(rows[0]["token_ids"]) == 1
    summary = build_report(bundle, read_runs([tmp_path / "partial"], bundle))
    row = next(r for r in summary["system_comparisons"] if r["cell_id"] == "n1024-h256" and r["phase"] == "measure" and r["repeat"] == 0)
    assert row["planned_pairs"] == row["unrecorded_jobs"] == 16
    assert row["controlled_coverage"] != "VALID"


def test_lifecycle_and_source_query_truncation_are_validity_failures(bundle, tmp_path):
    from tools.pd.bench_recompute.length_coverage import validate_run

    run(bundle, tmp_path / "b")
    r = read_runs([tmp_path / "b"], bundle)[0]
    before, after = r["health_before"], deepcopy(r["health_after"])
    after["directory"]["fragment_index"]["query_truncations"] += 1
    after["directory"]["readers"] = 1
    state = validate_run(r["rows"], before, r["health_after"], after,
                         group="b", strategy="selective", expected_count=16)
    assert state["status"] == "CONTROLLED_COVERAGE_NOT_ACHIEVED"
    assert any("query_truncations" in x for x in state["reasons"])
    assert any("readers" in x for x in state["reasons"])


def test_resource_check_follows_actual_p_only_workspace_reservation(bundle):
    from tools.pd.bench_recompute.length_coverage import validate_cell_health

    _, _, _, formal, _ = load_cell(bundle, "n1024-h256")
    state = asyncio.run(HTTP(formal[0].source_token_ids).fetch("unused"))
    validate_cell_health(state, "b")
    state["workers"][1]["recompute_workspace_bytes"] = 512 * 1024**2
    with pytest.raises(ValueError, match="fixed resource"):
        validate_cell_health(state, "b")


def test_gate_is_bound_to_the_current_implementation(bundle, tmp_path, monkeypatch):
    from tools.pd.bench_recompute import run_length_coverage as suite

    run(bundle, tmp_path / "gate", mode="r1_gate")
    args = SimpleNamespace(manifest=bundle, gate_root=tmp_path / "gate")
    plan = {"selected_cells": ["n1024-h256"]}
    suite.verify_gate(args, plan)
    monkeypatch.setattr(suite, "implementation_fingerprint", lambda: ({}, "changed-code"))
    with pytest.raises(ValueError, match="r=1 evidence"):
        suite.verify_gate(args, plan)
