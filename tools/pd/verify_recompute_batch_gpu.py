#!/usr/bin/env python3
"""P4 dual-GPU probe requiring an observed multi-request recompute batch.

Run against an enabled, otherwise idle P/D cluster with a fresh pool or unused
seed. This client does not load/copy weights. It preserves actual descriptors,
checks r=1 outputs, and leaves task quality and performance UNASSESSED.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache


@lru_cache(maxsize=1)
def _p3():
    """Reuse the existing wire/GPU checks without changing the P3 probe."""
    path = Path(__file__).with_name("verify_recompute_handoff_gpu.py")
    spec = importlib.util.spec_from_file_location("minisgl_p3_probe_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rpc(endpoint, message, timeout):
    return _p3().rpc(endpoint, message, timeout)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=2, help="2..8 simultaneous client requests")
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--ratios", default="0.15,0.3", help="Approximate ratios, cycled across requests")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def workload(vocab_size, seed, count):
    """Different source blocks and target lengths; every relocation is page aligned."""
    if (type(vocab_size) is not int or not 257 <= vocab_size < 2**31
            or type(count) is not int or not 2 <= count <= 8):
        raise ValueError("require vocab_size >=257 and 2..8 requests")
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        source = tuple(rng.randrange(vocab_size) for _ in range(256))
        prefix = tuple(rng.randrange(vocab_size) for _ in range(16 * (index + 1)))
        suffix = tuple(rng.randrange(vocab_size) for _ in range(5))
        cases.append((source, prefix + source + suffix))
    if len({source for source, _ in cases}) != count:
        raise ValueError("generated source blocks must be distinct")
    return tuple(cases)


def require_batch_evidence(records):
    """Require two distinct completed requests carrying the same actual P batch ID.

    The caller verifies that P's instance_id stayed unchanged across the run.
    A number of concurrent clients or separate singleton forwards is not proof.
    """
    groups, seen = defaultdict(list), set()
    for record in records:
        if record.get("completed") is not True:
            raise ValueError("incomplete request cannot prove batching")
        request_id = record.get("request_id")
        if not isinstance(request_id, str) or not request_id or request_id in seen:
            raise ValueError("batch evidence requires distinct request IDs")
        seen.add(request_id)
        descriptor = record.get("descriptor", {})
        _p3().require_actual_recompute(descriptor)
        metrics = descriptor["diagnostics"]["metrics"]
        size, sequence = metrics.get("batch_size"), metrics.get("batch_sequence")
        if (type(size) is not int or size < 1 or type(sequence) is not int or sequence < 1):
            raise ValueError("missing actual recompute batch_size/batch_sequence")
        groups[sequence].append((size, request_id))
    evidence = []
    for sequence, rows in sorted(groups.items()):
        sizes = {size for size, _ in rows}
        if len(sizes) != 1:
            raise ValueError("inconsistent size for one actual recompute batch")
        size = next(iter(sizes))
        if len(rows) > size:
            raise ValueError("more observed requests than the declared batch size")
        if size >= 2 and len(rows) >= 2:
            evidence.append({"batch_sequence": sequence, "batch_size": size,
                             "request_ids": sorted(request_id for _, request_id in rows)})
    if not evidence:
        raise ValueError("actual multi-request batch was not observed; increase batch budget/wait")
    return evidence


def _request(args, prompt, count, p_health, p_caps, d_caps, policy, records, case_id, phase):
    local = []
    try:
        return _p3()._request(args, prompt, count, p_health, p_caps, d_caps, policy, local)
    finally:
        for record in local:
            record.update(case_id=case_id, phase=phase)
        # Each worker has an independent connection/client and mutates only its
        # own record. The final report is serialized after every future joins.
        records.extend(local)


def _wave(args, cases, policies, p, p_caps, d_caps, records, phase):
    barrier = threading.Barrier(len(cases))

    def execute(index):
        barrier.wait(timeout=args.timeout)
        return _request(args, cases[index][1], args.output_tokens, p, p_caps, d_caps,
                        policies[index], records, index, phase)

    with ThreadPoolExecutor(max_workers=len(cases), thread_name_prefix="p4-probe") as executor:
        futures = [executor.submit(execute, index) for index in range(len(cases))]
        outcomes, errors = [], []
        for index, future in enumerate(futures):
            try:
                outcomes.append(future.result())
            except Exception as error:
                errors.append(f"case {index}: {type(error).__name__}: {error}")
        if errors:
            raise ValueError("; ".join(errors))
    return outcomes


def _decode_window(args, phase, report, action):
    reset = rpc(args.decode, {"op": "decode_observation_reset"}, args.timeout)
    if reset != {"status": "decode_observation_reset"}:
        raise ValueError("D does not support actual Decode observations")
    try:
        return action()
    finally:
        health = rpc(args.decode, {"op": "health"}, args.timeout)
        observation = health.get("decode_observation")
        if not isinstance(observation, dict) or observation.get("version") != 1:
            raise ValueError("missing versioned D Decode observation")
        report.setdefault("decode_observations", {})[phase] = observation


def run_smoke(args, report):
    from minisgl.disagg.pool_handoff_protocol import require_recompute_capabilities
    from minisgl.disagg.recompute_protocol import RecomputeRequestPolicy
    from minisgl.disagg.shared_dram_routing import compatible_history

    ratios = tuple(float(part) for part in args.ratios.split(","))
    if (not math.isfinite(args.timeout) or args.timeout <= 0
            or not 2 <= args.concurrency <= 8 or not 2 <= args.output_tokens <= 128
            or not ratios or any(not math.isfinite(r) or not 0 < r < 1 for r in ratios)):
        raise ValueError("require finite timeout, 2..8 clients, 2..128 outputs and ratios in (0,1)")
    p, d = (rpc(endpoint, {"op": "health"}, args.timeout)
            for endpoint in (args.prefill, args.decode))
    report["health_before"] = {"prefill": p, "decode": d}
    _p3().validate_devices(p, d)
    if (p.get("role") != "prefill" or d.get("role") != "decode"
            or any(peer.get("status") != "ready" for peer in (p, d))
            or any(peer.get("transfer_mode") != "shared_pool_handoff" for peer in (p, d))
            or not compatible_history(p, d) or p.get("layout") != d.get("layout")):
        raise ValueError("require ready compatible shared-pool P/D workers")
    if any(not isinstance(peer.get("instance_id"), str) or not peer["instance_id"] for peer in (p, d)):
        raise ValueError("P/D instance_id is required to qualify batch sequences and observations")
    require_recompute_capabilities(p.get("handoff_capabilities"), d.get("handoff_capabilities"))
    p_caps, d_caps = (rpc(endpoint, {"op": "capabilities"}, args.timeout)
                      for endpoint in (args.prefill, args.decode))
    report["capabilities"] = {"prefill": p_caps, "decode": d_caps}
    require_recompute_capabilities(p_caps.get("handoff_capabilities"),
                                   d_caps.get("handoff_capabilities"))
    if p.get("vocab_size") != d.get("vocab_size"):
        raise ValueError("P/D vocabulary differs")
    cases = workload(p.get("vocab_size"), args.seed, args.concurrency)
    limits = p.get("recompute_batch_limits", {})
    if limits.get("max_batch_size", 2) < 2:
        raise ValueError("P allows only singleton recompute batches")
    budget = limits.get("batch_tokens")
    if type(budget) is int and budget > 0 and sum(sorted(len(t) for _, t in cases)[:2]) > budget:
        raise ValueError("P whole-prompt batch token budget cannot fit two probe requests")
    report.update(seed=args.seed, concurrency=args.concurrency, ratios=list(ratios),
                  planned_requests=4 * len(cases),
                  workload=[{"case_id": i, "source_ids": list(source), "target_ids": list(target)}
                            for i, (source, target) in enumerate(cases)])
    records = report["requests"] = []
    for index, (source, _) in enumerate(cases):
        _request(args, source, 1, p, p_caps, d_caps, None, records, index, "source_warmfill")
    r1 = _decode_window(args, "r1", report, lambda: _wave(
        args, cases, [RecomputeRequestPolicy(ratio=1.0)] * len(cases),
        p, p_caps, d_caps, records, "r1"))
    evidence = report["batch_evidence"] = {"r1": require_batch_evidence(r1)}
    policies = [RecomputeRequestPolicy(ratio=ratios[i % len(ratios)]) for i in range(len(cases))]
    approx = _decode_window(args, "approximate", report, lambda: _wave(
        args, cases, policies, p, p_caps, d_caps, records, "approximate"))
    evidence["approximate"] = require_batch_evidence(approx)
    exact = [_request(args, target, args.output_tokens, p, p_caps, d_caps, None,
                      records, index, "accurate_baseline")
             for index, (_, target) in enumerate(cases)]
    report["r1_greedy_equal"] = [a["output_ids"] == b["output_ids"]
                                 for a, b in zip(r1, exact, strict=True)]
    report["approximate_greedy_equal"] = [a["output_ids"] == b["output_ids"]
                                          for a, b in zip(approx, exact, strict=True)]
    after = {"prefill": rpc(args.prefill, {"op": "health"}, args.timeout),
             "decode": rpc(args.decode, {"op": "health"}, args.timeout)}
    report["health_after"] = after
    if any(after[name].get("instance_id") != peer.get("instance_id")
           for name, peer in (("prefill", p), ("decode", d))):
        raise ValueError("Worker restarted during the probe; batch identity is ambiguous")
    if not all(report["r1_greedy_equal"]):
        raise ValueError("r=1 batched output differs from an accurate single-request baseline")
    report["status"] = "GPU_BATCH_SMOKE_PASS"


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.output.exists():
        print(f"ERROR: refusing to overwrite {args.output}", file=sys.stderr)
        return 2
    versions = {"python": platform.python_version()}
    for package in ("torch", "flashinfer-python", "flashinfer"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = {"status": "ERROR", "quality_gate": "UNASSESSED", "performance_gate": "UNASSESSED",
              "client_versions": versions, "prefill_endpoint": args.prefill,
              "decode_endpoint": args.decode,
              "workload_precondition": "Use an idle cluster and fresh pool or unused seed",
              "meaning": "Actual multi-request P batching and r1 functionality only; no quality/benefit gate",
              "decode_observation_meaning": "Service Decode forward wall-time rows; non-forward time is not physical GPU idle"}
    try:
        repo = str(Path(__file__).resolve().parents[2])
        report["client_git_head"] = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        report["client_git_dirty"] = bool(subprocess.check_output(
            ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"],
            text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        report["client_git_head"] = None
    started = time.perf_counter()
    try:
        run_smoke(args, report)
    except Exception as error:
        report.update(status="ERROR", error_type=type(error).__name__, error=str(error))
    report["client_total_wall_ms"] = (time.perf_counter() - started) * 1000
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"{report['status']}: {args.output}")
    return 0 if report["status"] == "GPU_BATCH_SMOKE_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
