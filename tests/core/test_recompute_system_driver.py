"""P5 driver contracts using streamed transport responses; no GPU claims."""

import asyncio
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace

import pytest
from tools.pd.bench_recompute import run_system as driver
from tools.pd.bench_recompute.make_system_workload import make_cases
from tools.pd.bench_recompute.system_workload import load_system_cases


def workload(tmp_path):
    source = list(range(512))
    rows = [
        {"id": "miss", "cohort": "nohit", "source_token_ids": source,
         "input_token_ids": list(range(3000, 3512)), "matches": []},
        {"id": "hit", "cohort": "highhit", "source_token_ids": source,
         "input_token_ids": [2000] * 16 + source[256:] + [2001] * 240,
         "matches": [{"source_start": 256, "target_start": 16, "length": 256}]},
    ]
    path = tmp_path / "workload.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def args_for(tmp_path, *extra):
    return driver.build_parser().parse_args([
        "--group", "b", "--url", "http://127.0.0.1:18080", "--enable-recompute",
        "--workload", str(workload(tmp_path)), "--output-dir", str(tmp_path / "results"),
        "--output-tokens", "2", "--warmup", "0", "--health-interval", "0.01", *extra])


def health():
    return {"status": "ready", "protocol": "bench-recompute-system-v1", "workers": [
        {"device": {"type": "cuda", "uuid": "gpu-p"}, "instance_id": "p", "active_requests": 0},
        {"device": {"type": "cuda", "uuid": "gpu-d"}, "instance_id": "d", "active_requests": 0}],
        "directory": {key: 0 for key in ("ready_pages", "staged_pages", "temporary_pages",
            "active_handoffs", "fragment_source_reserved_pages", "quarantined_pages")}}


class FakeHTTP:
    def __init__(self, *, truncate=False, mismatch=False):
        self.requests = []
        self.truncate, self.mismatch = truncate, mismatch

    async def fetch(self, url, **kwargs):
        state = health()
        state["directory"]["ready_pages"] = int(bool(self.requests))
        return state

    @asynccontextmanager
    async def transport(self, url, *, body, **kwargs):
        if url.endswith("/observations/reset"):
            yield SimpleNamespace(status=200, body=lambda: self.reset_body())
            return
        raw = json.loads(body)
        self.requests.append(raw)
        count = raw["max_tokens"]
        ids, policy = raw["prompt_token_ids"], raw.get("recompute_policy")
        token = sum(ids) % 100
        if self.mismatch and policy is None and len(ids) == 512 and ids[0] == 2000:
            token += 1
        actual = policy is not None and ids[0] == 2000
        full_reference = raw.get("force_full_prefill", False)
        metadata = {"version": 1, "handoff_version": 2 if actual or full_reference else 1,
            "cache_policy": "REQUEST_ONLY" if actual or full_reference else "EXACT", "pd_timings": {"t_p_prefill": 0.01},
            "diagnostics": {"version": 1, "metrics": {"selected_tokens": len(ids),
                "matched_tokens": 256, "batch_size": 2, "batch_sequence": 1}} if actual else None}
        if full_reference:
            metadata["diagnostics"] = {"version": 1, "metrics": {"accurate_full_prefill_tokens": len(ids)}}
        frames = [dict(request_id=raw["request_id"], index=i, token_id=token + i,
                       finished=i + 1 == count) for i in range(count - int(self.truncate))]
        frames.append({"benchmark_metadata": metadata})
        encoded = b"".join(("data: " + json.dumps(frame) + "\n\n").encode() for frame in frames)
        encoded += b"data: [DONE]\n\n"
        async def chunks():
            for i in range(0, len(encoded), 11):
                yield encoded[i:i + 11]
                await asyncio.sleep(0)
        yield SimpleNamespace(status=200, chunks=chunks)

    async def reset_body(self):
        return b'{"status":"decode_observation_reset"}'


def test_schedule_is_identical_across_groups_and_rejects_implicit_repeated_targets(tmp_path):
    args = args_for(tmp_path)
    cases = load_system_cases(args.workload)
    first = driver.make_schedule(args, cases)
    args.group = "a"
    assert first == driver.make_schedule(args, cases)
    args.requests = 3
    with pytest.raises(ValueError, match="distinct targets"):
        driver.make_schedule(args, cases)
    args.allow_repeat_targets = True
    assert len(driver.make_schedule(args, cases)) == 3


def test_open_loop_schedule_retains_all_offered_jobs_and_bounds_preplanning(tmp_path):
    args = args_for(tmp_path, "--load-kind", "poisson", "--qps", "100", "--seconds", "1",
                    "--allow-repeat-targets")
    cases = load_system_cases(args.workload)
    schedule = driver.make_schedule(args, cases)
    assert len(schedule) > 2
    assert all(a[0] < b[0] for a, b in zip(schedule, schedule[1:]))
    args.max_requests = 2
    with pytest.raises(ValueError, match="no arrivals were dropped"):
        driver.make_schedule(args, cases)
    args.qps = 0
    assert driver.make_schedule(args, cases) == []


@pytest.mark.parametrize("fault", ["warm", "cpu", "same_gpu", "profile"])
def test_preflight_rejects_uncontrolled_cache_or_fake_gpu_and_profiled_formal_samples(tmp_path, fault):
    args, state = args_for(tmp_path), health()
    if fault == "warm":
        state["directory"]["ready_pages"] = 1
    elif fault == "cpu":
        state["workers"][0]["device"]["type"] = "cpu"
    elif fault == "same_gpu":
        state["workers"][1]["device"]["uuid"] = "gpu-p"
    else:
        state["workers"][0]["recompute_profile_enabled"] = True
    with pytest.raises(ValueError):
        driver.validate_health(state, args)


def test_official_eager_baseline_retains_its_actual_overlap_scheduler(tmp_path):
    args = args_for(tmp_path)
    args.group = "a"
    backend = {"group": "a", "source_sha": driver.OFFICIAL_SHA, "tp_size": 1,
               "cuda_graph": False, "overlap_scheduling": True, "active_requests": 0}
    state = {"status": "ready", "protocol": "bench-token-v1", "policy": "least-inflight",
             "backends": [dict(backend), dict(backend)]}
    driver.validate_health(state, args)
    state["backends"][0]["cuda_graph"] = True
    with pytest.raises(ValueError):
        driver.validate_health(state, args)


def test_fragmented_sse_preserves_partial_tokens_on_length_failure(tmp_path):
    args = args_for(tmp_path)
    fake = FakeHTTP(truncate=True)
    record = asyncio.run(driver.measure(args.url, load_system_cases(args.workload)[1], args,
        origin=0, job_id="job", phase="measure", policy=driver._policy(args),
        transport=fake.transport))
    assert not record["ok"] and len(record["token_ids"]) == 1
    assert record["metadata"]["handoff_version"] == 2
    assert record["finished_s"] >= record["started_s"]


def test_system_run_warms_only_sources_then_measures_each_target_once(tmp_path):
    args, fake = args_for(tmp_path), FakeHTTP()
    report = asyncio.run(driver.run_experiment(args, transport=fake.transport, fetch=fake.fetch))
    assert report["status"] == "COMPLETE"
    rows = [json.loads(line) for line in (args.output_dir / "samples.jsonl").read_text().splitlines()]
    formal = [row for row in rows if row["phase"] == "measure"]
    assert len(formal) == 2 and all(row["ok"] for row in formal)
    assert fake.requests[0]["prompt_token_ids"] == list(range(512))
    assert fake.requests[0]["recompute_policy"] is None
    assert all(request["recompute_policy"] is not None for request in fake.requests[1:])
    assert all(row["policy_sha256"] is None for row in rows)
    assert report["summary"]["gate"]["status"] == "UNASSESSED"
    assert all(row["drain_end_s"] >= row["window_end_s"] for row in formal)
    with pytest.raises(FileExistsError):
        asyncio.run(driver.run_experiment(args, transport=fake.transport, fetch=fake.fetch))


def test_warmup_primes_selective_source_path_and_preserves_frozen_inputs(tmp_path):
    args, fake = args_for(tmp_path, "--warmup", "2"), FakeHTTP()
    original = args.workload.read_bytes()
    result = asyncio.run(driver.run_experiment(args, transport=fake.transport, fetch=fake.fetch))
    assert result["status"] == "COMPLETE"
    assert all(request["prompt_token_ids"] == list(range(512)) for request in fake.requests[:3])
    assert all(request["recompute_policy"]["ratio"] == .15 for request in fake.requests[1:3])
    assert (args.output_dir / "workload.jsonl").read_bytes() == original


def test_policy_copy_preserves_the_declared_file_bytes_and_hash(tmp_path):
    from tools.pd.bench_recompute.system_report import policy_sha256, load_system_policy

    args, fake = args_for(tmp_path), FakeHTTP()
    policy = {"schema_version": 1, "min_repeats": 3, "min_quality_cases": 1,
        "min_baseline_task_accuracy": .5, "max_task_accuracy_drop": .01,
        "min_success_rate": 1., "min_ttft_reduction_pct": 5.,
        "required_variant_ids": ["layer1-r0.15"], "required_benefit_strata": [
            {"cohort": "highhit", "load_kind": "closed_loop", "load_level": "2"}]}
    args.quality_policy = tmp_path / "policy.json"
    raw = json.dumps(policy, separators=(",  ", ":  ")).encode() + b"\n\n"
    args.quality_policy.write_bytes(raw)
    report = asyncio.run(driver.run_experiment(args, transport=fake.transport, fetch=fake.fetch))
    assert report["status"] == "COMPLETE"
    assert (args.output_dir / "quality-policy.json").read_bytes() == raw
    assert policy_sha256(load_system_policy(args.output_dir / "quality-policy.json")) == driver.sha256_file(args.quality_policy)
    assert report["summary"]["gate"]["status"] == "FAIL"  # Missing A/labels/repeats, never auto-pass.


@pytest.mark.parametrize("mismatch", [False, True])
def test_r1_gate_runs_accurate_targets_last_and_never_enters_performance(tmp_path, mismatch):
    args, fake = args_for(tmp_path, "--mode", "r1_gate"), FakeHTTP(mismatch=mismatch)
    report = asyncio.run(driver.run_experiment(args, transport=fake.transport, fetch=fake.fetch))
    assert report["status"] == ("ERROR" if mismatch else "COMPLETE")
    rows = [json.loads(line) for line in (args.output_dir / "samples.jsonl").read_text().splitlines()]
    gate = [row for row in rows if row["phase"] == "r1_gate"]
    refs = {row["request_id"]: row for row in rows if row["phase"] == "r1_reference"}
    assert len(gate) == len(refs) == 2 and all(row["ratio"] == 1 for row in gate)
    assert all(row["reference_request_id"] in refs for row in gate)
    assert not any(row["phase"] == "measure" for row in rows)
    assert report["summary"]["r1_gate"]["status"] == ("FAIL" if mismatch else "PASS")
    assert all(request["recompute_policy"] is None for request in fake.requests[-2:])


def test_generator_can_expand_distinct_targets_without_expanding_source_corpus():
    tokenizer = SimpleNamespace(all_special_ids=[], encode=lambda *a, **k: list(range(40)))
    cases = make_cases(tokenizer, [512, 1024], 20, cases_per_cohort=3)
    assert len(cases) == 24
    assert len({tuple(case["source_token_ids"]) for case in cases}) == 8
    assert len({tuple(case["input_token_ids"]) for case in cases}) == 24
