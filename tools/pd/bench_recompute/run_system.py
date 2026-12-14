#!/usr/bin/env python3
"""P5 system experiment against running A or B servers; never loads weights.

One invocation is one strategy/load/repeat. Restart Workers and the shared pool
between invocations for source-only experiments. The r=1 check runs separately
and puts accurate target references last, preventing target-cache leakage into
the performance run. No policy means no automatic quality/benefit verdict.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from uuid import uuid4

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.pd.bench_ab.common import OFFICIAL_SHA, get_json, http_request, sse_data, token_digest
from tools.pd.bench_recompute.common import finite_json, sha256_file
from tools.pd.bench_recompute.system_workload import load_system_cases

TIMINGS = {"t_p_prefill", "t_p_d2h_commit", "t_proxy_d_queue", "t_d_h2d_install", "t_d_step2"}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=("a", "b"), required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("measure", "r1_gate", "diagnostic"), default="measure")
    p.add_argument("--enable-recompute", action="store_true")
    p.add_argument("--b-strategy", choices=("selective", "accurate"), default="selective",
                   help="Explicit B mechanism control; accurate sends policy=None on enabled Workers")
    p.add_argument("--experiment-manifest", type=Path, help="Frozen length/coverage manifest")
    p.add_argument("--cell-id", help="One cell from --experiment-manifest")
    p.add_argument("--experiment-phase", choices=("pilot", "measure", "mechanism", "r1_gate", "diagnostic"))
    p.add_argument("--ratio", type=float, default=0.15)
    p.add_argument("--check-layer", type=int, default=1)
    p.add_argument("--repeat", type=int, default=0, help="Independent fresh-server repeat index")
    p.add_argument("--load-kind", choices=("closed_loop", "poisson"), default="closed_loop")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--requests", type=int, help="Default one request per distinct target")
    p.add_argument("--qps", type=float, default=0.5)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2, help="Source-only warmup, never target warmup")
    p.add_argument("--max-client-inflight", type=int, default=128)
    p.add_argument("--max-requests", type=int, default=100000)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--health-interval", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--allow-warm-cache", action="store_true",
                   help="Explicit carried-cache experiment; no source-only coverage claim")
    p.add_argument("--allow-repeat-targets", action="store_true",
                   help="Explicit repeated-target experiment; coverage may change online")
    p.add_argument("--quality-policy", type=Path, help="Frozen system policy; absent => UNASSESSED")
    return p


def variant_id(args):
    if args.group == "b" and getattr(args, "b_strategy", "selective") == "accurate":
        return "accurate"
    return f"layer{args.check_layer}-r{args.ratio:g}"


def make_schedule(args, cases):
    """Fixed offered arrivals independent of response speed, identical in A/B."""
    for name in ("concurrency", "output_tokens", "max_client_inflight", "max_requests"):
        if type(getattr(args, name)) is not int or getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if (args.repeat < 0 or not 1 <= args.check_layer < 256 or args.warmup < 0
            or not math.isfinite(args.ratio) or not 0 < args.ratio <= 1
            or any(not math.isfinite(x) or x <= 0 for x in
                   (args.seconds, args.timeout, args.health_interval))
            or not math.isfinite(args.qps) or args.qps < 0):
        raise ValueError("invalid experiment limits")
    if args.mode != "measure" and args.group != "b":
        raise ValueError("r1_gate/diagnostic modes require the B P/D frontend")
    if args.group == "b" and not args.enable_recompute:
        raise ValueError("B recompute is opt-in; pass --enable-recompute")
    if getattr(args, "b_strategy", "selective") == "accurate" and (
            args.group != "b" or args.mode != "measure"):
        raise ValueError("B accurate strategy is only a B measure control")
    if args.mode != "measure":
        offsets = [None] * len(cases)
    elif args.load_kind == "closed_loop":
        count = len(cases) if args.requests is None else args.requests
        if count < 1:
            raise ValueError("requests must be positive")
        offsets = [None] * count
    else:
        rng = random.Random(f"{args.seed}/{args.repeat}/arrivals/{args.qps:g}")
        offsets, offset = [], 0.0
        if args.qps:
            offset = rng.expovariate(args.qps)
            while offset < args.seconds:
                offsets.append(offset)
                if len(offsets) > args.max_requests:
                    raise ValueError("Poisson plan exceeds max-requests; no arrivals were dropped")
                offset += rng.expovariate(args.qps)
    if len(offsets) > args.max_requests:
        raise ValueError("schedule exceeds max-requests")
    if not args.allow_repeat_targets and len(offsets) > len(cases):
        raise ValueError("not enough distinct targets; generate more cases or explicitly allow repeats")
    targets = [case.input_token_ids for case in cases]
    if not args.allow_repeat_targets and len(set(targets)) != len(targets):
        raise ValueError("source-only experiments require distinct target token sequences")
    indices = list(range(len(cases)))
    random.Random(f"{args.seed}/{args.repeat}/cases").shuffle(indices)
    return [(offset, indices[i % len(indices)]) for i, offset in enumerate(offsets)]


def validate_health(health, args):
    if health.get("status") != "ready":
        raise ValueError("benchmark endpoint is not ready")
    if args.group == "a":
        backends = health.get("backends", [])
        if (health.get("protocol") != "bench-token-v1" or health.get("policy") != "least-inflight"
                or len(backends) != 2 or any(
                    not isinstance(b, dict) or b.get("group") != "a"
                    or b.get("source_sha") != OFFICIAL_SHA or b.get("tp_size") != 1
                    or b.get("cuda_graph") is not False
                    or type(b.get("overlap_scheduling")) is not bool
                    for b in backends)):
            raise ValueError("A requires pinned official dual TP=1 eager least-inflight service")
        if any(b.get("active_requests", 0) for b in backends):
            raise ValueError("A requires idle official Workers before source warmfill")
        return
    workers = health.get("workers", [])
    if health.get("protocol") != "bench-recompute-system-v1" or len(workers) != 2:
        raise ValueError("B requires the dedicated P5 P/D SSE frontend")
    devices = [worker.get("device", {}) for worker in workers]
    if (any(d.get("type") != "cuda" or not d.get("uuid") for d in devices)
            or devices[0]["uuid"] == devices[1]["uuid"]):
        raise ValueError("B requires two distinct CUDA GPU UUIDs")
    if any(worker.get("recompute_profile_enabled", False) for worker in workers):
        if args.mode != "diagnostic":
            raise ValueError("profile-enabled Workers cannot produce formal performance samples")
    elif args.mode == "diagnostic":
        raise ValueError("diagnostic mode requires --pd-recompute-profile on the P Worker")
    if not args.allow_warm_cache:
        directory = health.get("directory", {})
        fields = ("ready_pages", "staged_pages", "temporary_pages", "active_handoffs",
                  "fragment_source_reserved_pages", "quarantined_pages")
        if any(type(directory.get(key)) is not int or directory[key] != 0 for key in fields):
            raise ValueError("source-only run requires an empty fresh pool; restart before each run")
        if any(worker.get("active_requests", 0) or worker.get("cached_tokens", 0)
               for worker in workers):
            raise ValueError("source-only run requires idle Workers without cached targets")


def _validate_timings(value):
    if (not isinstance(value, dict) or set(value) - TIMINGS
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                   for x in value.values())):
        raise ValueError("invalid handoff timing metadata")
    return value


def _record(case, args, *, origin, job_id, phase, policy, planned=None, started=None):
    started = time.perf_counter() if started is None else started
    planned = started if planned is None else planned
    return {"schema_version": 1, "request_id": str(uuid4()), "job_id": job_id,
        "group": args.group, "case_id": case.case_id, "purpose": case.purpose,
        "cohort": case.cohort, "phase": phase, "variant_id": variant_id(args),
        "ratio": (None if args.group == "b" and policy is None else
                  policy["ratio"] if policy is not None else args.ratio),
        "execution_strategy": ("official" if args.group == "a" else
                               "selective" if policy is not None else "accurate"),
        "experiment_id": getattr(args, "experiment_id", ""),
        "experiment_sha256": getattr(args, "experiment_sha256", None),
        "cell_id": getattr(args, "cell_id", None) or "",
        "experiment_phase": getattr(args, "experiment_phase", None) or "",
        "check_layer": args.check_layer, "repeat": args.repeat,
        "load_kind": args.load_kind, "load_level": (str(args.concurrency)
            if args.load_kind == "closed_loop" else f"{args.qps:g}"),
        "offered_qps": args.qps if args.load_kind == "poisson" else None,
        "input_tokens": len(case.input_token_ids), "requested_output_tokens": args.output_tokens,
        "prompt_sha256": token_digest(case.input_token_ids),
        "expected_matched_tokens": case.expected_matched_tokens,
        "expected_coverage": case.expected_coverage, "expected_token_ids": list(case.expected_token_ids),
        "scheduled_s": planned - origin, "started_s": started - origin,
        "cache_condition": ("repeated_targets" if args.allow_repeat_targets
                            else "carried" if args.allow_warm_cache else "source_only"),
        "target_repetition_allowed": args.allow_repeat_targets,
        "token_ids": [], "token_times_s": [], "timings": {}, "metadata": {}, "ok": False}


async def measure(url, case, args, *, origin, job_id, phase, policy, planned=None,
                  transport=http_request):
    record = _record(case, args, origin=origin, job_id=job_id, phase=phase, policy=policy,
                     planned=planned)
    payload = {"prompt_token_ids": list(case.input_token_ids), "max_tokens": args.output_tokens,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "request_id": record["request_id"]}
    if args.group == "b":
        payload["recompute_policy"] = policy
        if phase == "r1_reference":
            payload["force_full_prefill"] = True

    async def collect():
        done = False
        async with transport(url.rstrip("/") + "/v1/chat/completions", method="POST",
                             body=json.dumps(payload).encode(), timeout=args.timeout,
                             headers={"Content-Type": "application/json"}) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.body())[:1000]!r}")
            backend = getattr(response, "headers", {}).get("x-bench-backend")
            if backend is not None:
                record["backend_index"] = int(backend)
            async for data in sse_data(response.chunks()):
                if data == "[DONE]":
                    done = True
                    break
                item = json.loads(data)
                if "error" in item:
                    raise RuntimeError(str(item["error"]))
                if "benchmark_metadata" in item:
                    if args.group != "b" or record["metadata"]:
                        raise ValueError("unexpected/duplicate P5 metadata")
                    meta = item["benchmark_metadata"]
                    if (not isinstance(meta, dict) or meta.get("version") != 1
                            or meta.get("handoff_version") not in (1, 2)
                            or meta.get("cache_policy") !=
                            ("REQUEST_ONLY" if meta["handoff_version"] == 2 else "EXACT")):
                        raise ValueError("invalid actual handoff metadata")
                    record["metadata"] = meta
                    for name, counts in meta.get("copy_payloads", {}).items():
                        if (name not in ("fragment_restore", "exact_prefix_restore", "prefill_offload", "decode_install")
                                or not isinstance(counts, dict)
                                or set(counts) != {"payload_bytes", "local_payload_bytes", "remote_payload_bytes"}
                                or any(type(v) is not int or v < 0 for v in counts.values())
                                or counts["payload_bytes"] != counts["local_payload_bytes"] + counts["remote_payload_bytes"]):
                            raise ValueError("invalid completed KV copy payload accounting")
                    record["timings"].update(_validate_timings(meta.get("pd_timings", {})))
                    continue
                if "pd_timings" in item:
                    record["timings"].update(_validate_timings(item["pd_timings"]))
                    continue
                index, token = len(record["token_ids"]), item.get("token_id")
                if (type(token) is not int or not 0 <= token < 2**31
                        or item.get("request_id") != record["request_id"]
                        or type(item.get("index")) is not int or item["index"] != index
                        or type(item.get("finished")) is not bool
                        or item["finished"] != (index + 1 == args.output_tokens)
                        or index >= args.output_tokens):
                    raise ValueError("invalid or out-of-order SSE token")
                record["token_ids"].append(token)
                record["token_times_s"].append(time.perf_counter() - origin)
            if not done or len(record["token_ids"]) != args.output_tokens:
                raise ValueError("incomplete stream or incorrect output length")
            if args.group == "b" and not record["metadata"]:
                raise ValueError("B returned no actual handoff metadata")
            if args.group == "b" and phase == "r1_reference":
                meta = record["metadata"]
                if (meta.get("handoff_version") != 2 or meta.get("cache_policy") != "REQUEST_ONLY"
                        or (meta.get("diagnostics") or {}).get("metrics", {}).get("accurate_full_prefill_tokens")
                            != record["input_tokens"]):
                    raise ValueError("accurate r=1 reference did not confirm full private Prefill")
    try:
        await asyncio.wait_for(collect(), args.timeout)
        record["ok"] = True
    except Exception as error:
        record.update(error_type=type(error).__name__, error=str(error))
    except (asyncio.CancelledError, KeyboardInterrupt) as error:
        record.update(error_type=type(error).__name__, error="client execution cancelled",
                      cancelled=True)
        error.partial_record = record
        raise
    finally:
        record["finished_s"] = time.perf_counter() - origin
    return record


def _policy(args, ratio=None):
    return {"ratio": args.ratio if ratio is None else ratio, "check_layer": args.check_layer,
            "min_hit_tokens": 256, "policy_version": 1}


async def run_experiment(args, *, transport=http_request, fetch=get_json):
    from dataclasses import replace
    from tools.pd.bench_recompute.system_report import load_system_policy, summarize
    from tools.pd.bench_recompute.system_observation import summarize_observations
    from tools.pd.bench_recompute.length_coverage import (
        cell_file, implementation_fingerprint, prepare_run, request_observation,
        validate_cell_health, validate_run,
    )

    cases = load_system_cases(args.workload)
    cell, held_out = prepare_run(args, cases)
    if any(len(case.expected_token_ids) > args.output_tokens for case in cases):
        raise ValueError("quality labels must fit the strict output length")
    schedule = make_schedule(args, cases)
    policy = load_system_policy(args.quality_policy)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    origin, run_id = time.perf_counter(), str(uuid4())
    report = {"status": "RUNNING", "schema_version": 1, "run_id": run_id,
              "interpretation": "A/B system comparison; not a DRAM-only causal attribution",
              "quality_gate": "UNASSESSED", "performance_gate": "UNASSESSED"}
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(workload_sha256=sha256_file(args.workload), run_id=run_id,
                  policy_sha256=sha256_file(args.quality_policy) if args.quality_policy else None,
                  schedule=[{"offset_s": offset, "case_id": cases[index].case_id}
                            for offset, index in schedule])
    if cell is not None:
        config["implementation_files"], config["implementation_sha256"] = implementation_fingerprint()
    if args.group == "a":
        config["external_precondition"] = (
            "Restart both official Workers before each source-only invocation; "
            "the A health endpoint cannot verify that their prefix caches are empty")
    try:
        config["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
            cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
        config["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, text=True))
    except (OSError, subprocess.CalledProcessError):
        config["git_head"] = None
    def save(path, value):
        path.write_text(json.dumps(finite_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    save(output / "run.json", config)
    frozen_workload = args.workload.read_bytes()
    if hashlib.sha256(frozen_workload).hexdigest() != config["workload_sha256"]:
        raise ValueError("workload changed while freezing the experiment")
    (output / "workload.jsonl").write_bytes(frozen_workload)
    if cell is not None:
        raw_manifest = args.experiment_manifest.read_bytes()
        if hashlib.sha256(raw_manifest).hexdigest() != args.experiment_sha256:
            raise ValueError("experiment manifest changed while freezing")
        (output / "experiment-manifest.json").write_bytes(raw_manifest)
        (output / "warmup-workload.jsonl").write_bytes(cell_file(
            args.experiment_manifest, cell["warmup"]).read_bytes())
    if policy is not None:
        frozen = args.quality_policy.read_bytes()
        if hashlib.sha256(frozen).hexdigest() != getattr(policy, "sha256", None):
            raise ValueError("policy changed while freezing the startup declaration")
        (output / "quality-policy.json").write_bytes(frozen)
    records, health_records = [], []
    stop = asyncio.Event()
    async def health_sample():
        try:
            state = await fetch(args.url.rstrip("/") + "/health", timeout=min(10, args.timeout))
            health_records.append({"client_s": time.perf_counter() - origin, "health": state})
            return state
        except Exception as error:
            health_records.append({"client_s": time.perf_counter() - origin,
                                  "error": f"{type(error).__name__}: {error}"})
            raise
    async def observer():
        while not stop.is_set():
            try:
                await health_sample()
            except Exception:
                pass  # Health failures remain visible in health.jsonl.
            try:
                await asyncio.wait_for(stop.wait(), args.health_interval)
            except asyncio.TimeoutError:
                pass
    async def perform(case, job, phase, requested_policy, planned=None):
        try:
            record = await measure(args.url, case, args, origin=origin, job_id=job, phase=phase,
                                   policy=requested_policy, planned=planned, transport=transport)
        except (asyncio.CancelledError, KeyboardInterrupt) as error:
            record = getattr(error, "partial_record", None)
            if record is not None:
                retain(record)
            raise
        retain(record)
        return record

    def retain(record):
        if record["phase"] in ("r1_reference", "source_warmfill", "warmup"):
            record["ratio"] = None
        record["run_id"] = run_id
        record["policy_sha256"] = config["policy_sha256"]
        record["workload_sha256"] = config["workload_sha256"]
        if cell is not None:
            record["implementation_sha256"] = config["implementation_sha256"]
            record["length_coverage"] = request_observation(record)
        records.append(record)

    background = None
    pending = []
    window_start = window_end = None
    phase = "r1_gate" if args.mode == "r1_gate" else args.mode
    requested = (None if args.group == "a" or args.b_strategy == "accurate" else
                 _policy(args, 1.0 if args.mode == "r1_gate" else None))
    try:
        before = await health_sample()
        validate_health(before, args)
        if cell is not None:
            validate_cell_health(before, args.group)
        report["health_before"] = before
        # Unique source content only; accurate target requests are forbidden here.
        sources = list(dict.fromkeys(case.source_token_ids for case in cases))
        old_output = args.output_tokens
        args.output_tokens = 2
        try:
            source_dispatch = []
            for index, source in enumerate(sources):
                for replica in range(2 if cell is not None and args.group == "a" else 1):
                    source_job = (f"source-{index}-{replica}" if cell is not None and args.group == "a"
                                  else f"source-{index}")
                    case = replace(cases[0], case_id=source_job, input_token_ids=source,
                                   matches=(), purpose="synthetic", expected_token_ids=())
                    record = await perform(case, source_job, "source_warmfill", None)
                    source_dispatch.append(record.get("backend_index"))
                    if not record["ok"]:
                        raise RuntimeError("source warmfill failed; formal requests were not started")
            if cell is not None:
                report["source_preparation"] = {"backend_indices": source_dispatch,
                    "source_requests": len(source_dispatch), "output_tokens": 2}
                if args.group == "a" and sorted(source_dispatch, key=str) != [0, 1]:
                    raise ValueError("source warmfill did not confirm both A Unified backends")
                if args.group == "b":
                    ready = (await health_sample()).get("directory", {})
                    if (ready.get("ready_pages", 0) < 512
                            or ready.get("fragment_index", {}).get("contents") != 32):
                        raise ValueError("fixed 8192-token source is not fully READY/registered")
            for index in range(0 if held_out else args.warmup):
                source = sources[index % len(sources)]
                case = replace(cases[0], case_id=f"warmup-{index}", input_token_ids=source,
                               matches=(), purpose="synthetic", expected_token_ids=())
                warm_policy = requested
                if not (await perform(case, f"warmup-{index}", "warmup", warm_policy))["ok"]:
                    raise RuntimeError("source-only warmup failed")
        finally:
            args.output_tokens = old_output
        for index, warm in enumerate(held_out):
            if not (await perform(warm, f"warmup-{index}", "warmup", requested))["ok"]:
                raise RuntimeError("held-out same-shape warmup failed")
        if args.group == "b":
            async with transport(args.url.rstrip("/") + "/observations/reset", method="POST",
                                 body=b"{}", timeout=args.timeout,
                                 headers={"Content-Type": "application/json"}) as response:
                if response.status != 200 or json.loads(await response.body()) != {
                        "status": "decode_observation_reset"}:
                    raise ValueError("D observation window reset failed")
        report["health_window_start"] = await health_sample()
        background = asyncio.create_task(observer())
        window_start = time.perf_counter()
        active = 0
        lock = asyncio.Lock()
        next_job = 0
        async def execute(index, planned):
            nonlocal active
            case = cases[schedule[index][1]]
            if active >= args.max_client_inflight:
                record = _record(case, args, origin=origin, job_id=f"job-{index}", phase=phase,
                                 policy=requested, planned=planned)
                record.update(finished_s=record["started_s"], error_type="ClientAdmissionFull",
                              error="bounded client limit reached", dispatch_state="not_dispatched")
                retain(record)
                return record
            active += 1
            try:
                return await perform(case, f"job-{index}", phase, requested, planned)
            finally:
                active -= 1
        async def lane():
            nonlocal next_job
            while True:
                async with lock:
                    index, next_job = next_job, next_job + 1
                if index >= len(schedule):
                    return
                await execute(index, time.perf_counter())
        if args.mode != "measure" or args.load_kind == "closed_loop":
            pending.extend(asyncio.create_task(lane())
                           for _ in range(min(args.concurrency, len(schedule))))
            await asyncio.gather(*pending)
            window_end = time.perf_counter()
        else:
            for index, (offset, _) in enumerate(schedule):
                planned = window_start + offset
                await asyncio.sleep(max(0, planned - time.perf_counter()))
                pending.append(asyncio.create_task(execute(index, planned)))
            await asyncio.sleep(max(0, window_start + args.seconds - time.perf_counter()))
            window_end = window_start + args.seconds
            await asyncio.gather(*pending)
        drained = time.perf_counter()
        selected = [record for record in records if record["phase"] == phase]
        for record in selected:
            record.update(window_start_s=window_start - origin, window_end_s=window_end - origin,
                          drain_end_s=drained - origin, phase_finished_s=drained - origin)
        report["window"] = {"start_s": window_start - origin, "end_s": window_end - origin,
                            "drain_end_s": drained - origin, "planned_requests": len(schedule)}
        if args.mode == "r1_gate":
            # Accurate target references are deliberately LAST; exit after this phase.
            for record in selected:
                case = next(case for case in cases if case.case_id == record["case_id"])
                ref = await perform(case, record["job_id"], "r1_reference", None)
                record["reference_request_id"] = ref["request_id"]
                record["reference_token_ids"] = ref["token_ids"] if ref["ok"] else None
                meta = record.get("metadata") or {}
                metrics = (meta.get("diagnostics") or {}).get("metrics", {})
                actual = (meta.get("handoff_version") == 2
                          and metrics.get("selected_tokens") == record["input_tokens"]
                          if case.expected_matched_tokens else meta.get("handoff_version") == 1)
                record["r1_equal"] = (record["ok"] and ref["ok"] and actual
                                      and record["token_ids"] == ref["token_ids"])
            if not all(record["r1_equal"] for record in selected):
                raise ValueError("r=1 output gate failed; inspect raw failed requests")
        after = await health_sample()
        if args.group == "b":
            deadline = time.perf_counter() + min(args.timeout, 10.0)
            def busy(state):
                return (any(w.get("active_requests", 0) for w in state["workers"])
                        or any(state["directory"].get(key, 0) for key in
                               ("active_handoffs", "temporary_pages", "fragment_source_reserved_pages")))
            while busy(after) and time.perf_counter() < deadline:
                await asyncio.sleep(0.05)
                after = await health_sample()
            if busy(after):
                raise ValueError("P/D contexts or temporary/source grants did not drain")
        report["health_after"] = after
        if args.group == "b":
            first = [w.get("instance_id") for w in before["workers"]]
            last = [w.get("instance_id") for w in after["workers"]]
            if not all(first) or first != last:
                raise ValueError("Worker restart makes cache and batch identities ambiguous")
        report["status"] = "COMPLETE" if all(record["ok"] for record in records) else "REQUEST_FAILURES"
    except (asyncio.CancelledError, KeyboardInterrupt) as error:
        report.update(status="CANCELLED", error_type=type(error).__name__,
                      error="client execution interrupted; pending requests were cancelled and drained")
    except Exception as error:
        report.update(status="ERROR", error_type=type(error).__name__, error=str(error))
    finally:
        # No request/lane may append a record after artifacts have been written.
        # In particular a cancelled Poisson producer still owns previously sent
        # HTTP requests, even when they were not yet awaited by gather().
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        stop.set()
        if background is not None:
            await background
        if report["status"] == "CANCELLED" or window_start is not None and report["status"] == "ERROR":
            terminal = time.perf_counter()
            seen_jobs = {r["job_id"] for r in records if r["phase"] == phase}
            for index, (offset, case_index) in enumerate(schedule):
                if f"job-{index}" in seen_jobs:
                    continue
                planned = (window_start + offset
                           if window_start is not None and offset is not None else terminal)
                # An interrupted future arrival was never issued. Preserve its
                # original offered time separately; no synthetic future wall
                # interval is presented as time actually spent by an HTTP call.
                record = _record(cases[case_index], args, origin=origin,
                    job_id=f"job-{index}", phase=phase, policy=requested,
                    planned=min(planned, terminal), started=terminal)
                record.update(finished_s=terminal - origin, planned_arrival_s=planned - origin,
                    dispatch_state="not_dispatched", cancelled=True,
                    error_type="CancelledBeforeDispatch" if report["status"] == "CANCELLED"
                    else "AbortedBeforeDispatch", error="experiment stopped before this planned request")
                retain(record)
            selected = [r for r in records if r["phase"] == phase]
            if window_start is not None:
                end = min(terminal, window_start + args.seconds) if args.load_kind == "poisson" else terminal
                for record in selected:
                    record.update(window_start_s=window_start - origin, window_end_s=end - origin,
                                  drain_end_s=terminal - origin, phase_finished_s=terminal - origin)
                report["window"] = {"start_s": window_start - origin, "end_s": end - origin,
                    "drain_end_s": terminal - origin, "planned_requests": len(schedule), "interrupted": True}
        for name, rows in (("samples.jsonl", records), ("health.jsonl", health_records)):
            with (output / name).open("x") as handle:
                for row in rows:
                    handle.write(json.dumps(finite_json(row), ensure_ascii=False, allow_nan=False) + "\n")
        report["observations"] = summarize_observations(health_records, records,
            window_start=report.get("health_window_start"), final_health=report.get("health_after"))
        report["summary"] = summarize(records, policy=policy)
        if cell is not None:
            report["length_coverage"] = validate_run(records, report.get("health_before"),
                report.get("health_window_start"), report.get("health_after"), group=args.group,
                strategy=args.b_strategy, expected_count=len(schedule))
        save(output / "report.json", report)
    return report


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        report = asyncio.run(run_experiment(args))
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(f"{report['status']}: {args.output_dir / 'report.json'}")
    print("System quality/benefit decisions require the predeclared policy and both A/B reports")
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
