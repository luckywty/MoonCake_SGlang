#!/usr/bin/env python3
"""P3 GPU smoke against an already running, explicitly enabled P/D cluster.

Checks actual v2 REQUEST_ONLY handoffs and r=1 greedy agreement. It does not
load weights, change the cluster, or assess approximate task quality/TTFT gain.
Run on the shared-pool host with the same Python environment as the Workers.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import socket
import subprocess
import sys
import time
from threading import BoundedSemaphore
from uuid import uuid4


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", required=True, help="P control endpoint host:port")
    parser.add_argument("--decode", required=True, help="D control endpoint host:port")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument("--ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def workload(vocab_size, seed):
    """One exact source block and a page-shifted target, using fixed raw IDs."""
    if type(vocab_size) is not int or not 257 <= vocab_size < 2**31:
        raise ValueError("Worker must report vocab_size >=257 for the raw-token smoke")
    rng = random.Random(seed)
    source = tuple(rng.randrange(vocab_size) for _ in range(256))
    prefix = tuple(rng.randrange(vocab_size) for _ in range(16))
    suffix = tuple(rng.randrange(vocab_size) for _ in range(5))
    return source, prefix + source + suffix


def validate_devices(prefill, decode):
    """A CPU/reference Worker or unknown physical identity cannot pass GPU smoke."""
    devices = [peer.get("device", {}) for peer in (prefill, decode)]
    if any(device.get("type") != "cuda" for device in devices):
        raise ValueError("P and D workers must both report real CUDA devices")
    identities = [device.get("uuid") for device in devices]
    if any(not isinstance(identity, str) or not identity for identity in identities):
        raise ValueError("GPU UUID is required to verify two physical devices")
    if identities[0] == identities[1]:
        raise ValueError("P and D must run on distinct physical GPUs")


def require_actual_recompute(descriptor):
    if descriptor.get("version") != 2:
        raise ValueError("expected actual v2 recompute; an accurate v1 fallback cannot pass")
    if descriptor.get("cache_policy") != "REQUEST_ONLY":
        raise ValueError("expected actual REQUEST_ONLY result")
    relocated = descriptor.get("diagnostics", {}).get("metrics", {}).get("relocated_matches")
    if type(relocated) is not int or relocated < 1:
        raise ValueError("smoke requires relocated non-prefix matches; use a fresh pool or unused seed")


def rpc(endpoint, message, timeout):
    from minisgl.disagg.control import Channel, endpoint_address

    with socket.create_connection(endpoint_address(endpoint), timeout=timeout) as sock:
        channel = Channel(sock, timeout)
        channel.send(message)
        reply = channel.receive()
    if reply.get("status") == "error":
        raise ValueError(reply.get("error", "Worker rejected smoke metadata request"))
    return reply


def _request(args, prompt, count, p_health, p_caps, d_caps, policy, records):
    from minisgl.disagg.client import response
    from minisgl.disagg.control import Channel, StartRequest, endpoint_address
    from minisgl.disagg.pool_handoff_client import stream_shared_pool

    request = StartRequest(str(uuid4()), 0, tuple(prompt), count, True)
    record = {"request_id": request.transfer_id, "prompt_ids": list(prompt),
              "requested_tokens": count, "policy": policy.to_object() if policy else None,
              "output_ids": [], "client_token_wall_ms": [], "timings": {}}
    records.append(record)
    with socket.create_connection(endpoint_address(args.prefill), timeout=args.timeout) as sock:
        channel = Channel(sock, args.timeout)

        class ObservedChannel:
            def send(self, message):
                channel.send(message)

            def receive(self):
                message = channel.receive()
                if message.get("status") == "pool_handoff":
                    # Capture what the Worker actually sent, before any proxy parsing.
                    record["descriptor"] = message["descriptor"]
                return message

        def admit(descriptor, remaining):
            d_sock = socket.create_connection(endpoint_address(args.decode),
                                               timeout=min(args.timeout, remaining))
            d_channel = Channel(d_sock, min(args.timeout, remaining))
            try:
                d_channel.send({"op": "admit_from_shared_pool", "attempt_id": str(uuid4()),
                                "descriptor": descriptor.to_object()})
                admitted = response(d_channel, "admitted")
                if admitted.get("transfer_id") != request.transfer_id:
                    raise ValueError("Decode acknowledged another request")
                return d_channel
            except BaseException:
                d_sock.close()
                raise

        started = time.perf_counter()
        stream = stream_shared_pool(
            request, ObservedChannel(), p_health["shared_dram"], admit, timeout=args.timeout,
            queue_timeout=args.timeout, backoff=0.01, queue_slots=BoundedSemaphore(1),
            timings=record["timings"], recompute_policy=policy,
            prefill_capabilities=p_caps.get("handoff_capabilities"),
            decode_capabilities=d_caps.get("handoff_capabilities"),
        )
        try:
            for token in stream:
                record["output_ids"].append(token)
                record["client_token_wall_ms"].append((time.perf_counter() - started) * 1000)
        finally:
            stream.close()
    if len(record["output_ids"]) != count:
        raise ValueError("strict output length check failed")
    if "descriptor" not in record:
        raise ValueError("Worker returned no observable shared-pool descriptor")
    if policy is not None:
        require_actual_recompute(record["descriptor"])
    record["completed"] = True
    return record


def run_smoke(args, report):
    from minisgl.disagg.pool_handoff_protocol import require_recompute_capabilities
    from minisgl.disagg.recompute_protocol import RecomputeRequestPolicy
    from minisgl.disagg.shared_dram_routing import compatible_history

    if (not math.isfinite(args.timeout) or args.timeout <= 0
            or not math.isfinite(args.ratio) or not 0 < args.ratio < 1
            or not 2 <= args.output_tokens <= 128):
        raise ValueError("require finite timeout>0, 0<ratio<1, and 2..128 output tokens")
    p, d = (rpc(endpoint, {"op": "health"}, args.timeout)
            for endpoint in (args.prefill, args.decode))
    report["health_before"] = {"prefill": p, "decode": d}
    validate_devices(p, d)
    if (p.get("role") != "prefill" or d.get("role") != "decode"
            or any(peer.get("status") != "ready" for peer in (p, d))
            or any(peer.get("transfer_mode") != "shared_pool_handoff" for peer in (p, d))
            or not compatible_history(p, d) or p.get("layout") != d.get("layout")):
        raise ValueError("Workers must be ready, model-compatible shared-pool P/D peers")
    require_recompute_capabilities(p.get("handoff_capabilities"), d.get("handoff_capabilities"))
    p_caps, d_caps = (rpc(endpoint, {"op": "capabilities"}, args.timeout)
                      for endpoint in (args.prefill, args.decode))
    report["capabilities"] = {"prefill": p_caps, "decode": d_caps}
    require_recompute_capabilities(p_caps.get("handoff_capabilities"),
                                   d_caps.get("handoff_capabilities"))
    if p.get("vocab_size") != d.get("vocab_size"):
        raise ValueError("P/D vocabulary differs")
    source, target = workload(p.get("vocab_size"), args.seed)
    report["seed"] = args.seed
    records = report["requests"] = []
    # Source warmfill occurs before all target requests. Exact target is last
    # so its own accurately cached chunks cannot mask non-prefix source reuse.
    _request(args, source, 1, p, p_caps, d_caps, None, records)
    r1 = _request(args, target, args.output_tokens, p, p_caps, d_caps,
                  RecomputeRequestPolicy(ratio=1.0), records)
    approx = _request(args, target, args.output_tokens, p, p_caps, d_caps,
                      RecomputeRequestPolicy(ratio=args.ratio), records)
    exact = _request(args, target, args.output_tokens, p, p_caps, d_caps, None, records)
    report["r1_greedy_equal"] = r1["output_ids"] == exact["output_ids"]
    report["approximate_greedy_equal"] = approx["output_ids"] == exact["output_ids"]
    report["health_after"] = {
        "prefill": rpc(args.prefill, {"op": "health"}, args.timeout),
        "decode": rpc(args.decode, {"op": "health"}, args.timeout),
    }
    if not report["r1_greedy_equal"]:
        raise ValueError("r=1 full-selection output differs from complete accurate Prefill/Decode")
    report["status"] = "GPU_SMOKE_PASS"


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
              "workload_precondition": "Use a fresh pool or unused seed; no earlier exact target material",
              "meaning": "Functional dual-GPU/v2/r1 smoke only; no task quality or net-benefit claim"}
    try:
        report["client_git_head"] = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        report["client_git_head"] = None
    try:
        run_smoke(args, report)
    except Exception as error:
        report.update(status="ERROR", error_type=type(error).__name__, error=str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"{report['status']}: {args.output}")
    return 0 if report["status"] == "GPU_SMOKE_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
