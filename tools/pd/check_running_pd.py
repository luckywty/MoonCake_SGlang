#!/usr/bin/env python3
"""Check a running 1P/1D SHM service, real history recovery and token-level latency.

PYTHONPATH=python python tools/pd/check_running_pd.py --model /models/Qwen3-8B
The existing service owns all GPU/SHM resources. This client never clears caches.
Latency measurements use PDClient's integer token stream, excluding HTTP and
tokenization; the HTTP gateway is checked separately with a non-streaming call.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


def percentile(values, fraction):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def token_metrics(times, elapsed):
    return {
        "ttft_s": times[0] if times else None,
        "tpot_s": (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None,
        "first_decode_gap_s": times[1] - times[0] if len(times) > 1 else None,
        "latency_to_last_token_s": times[-1] if times else None,
        "elapsed_s": elapsed,
    }


def summarize(records, elapsed):
    successful = [r for r in records if r["ok"]]
    result = {
        "attempted": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "failure_rate": (len(records) - len(successful)) / len(records) if records else None,
        "batch_elapsed_s": elapsed,
        "successful_output_tokens_per_second": sum(len(r["token_ids"]) for r in successful)
        / elapsed,
        "successful_requests_per_second": len(successful) / elapsed,
        "errors": dict(Counter(r["error_type"] for r in records if not r["ok"])),
    }
    for key in ("ttft_s", "tpot_s", "first_decode_gap_s", "elapsed_s"):
        values = [r[key] for r in successful]
        result[key] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
    return result


class Cancellation:
    def __init__(self, stop):
        self.stop, self.expired = stop, threading.Event()

    def is_set(self):
        return self.stop.is_set() or self.expired.is_set()


def measure(client, ids, count, *, phase, timeout, stop, clock=time.perf_counter):
    request_id = str(uuid4())
    record = {
        "request_id": request_id,
        "phase": phase,
        "input_tokens": len(ids),
        "requested_output_tokens": count,
        "prompt_ids": list(ids),
        "token_ids": [],
        "token_times_s": [],
        "ok": False,
    }
    cancel = Cancellation(stop)
    timer = threading.Timer(timeout, cancel.expired.set)
    timer.daemon = True
    iterator = None
    started = clock()  # Includes admission, connection, reserve and Prefill.
    timer.start()
    try:
        iterator = client.stream(ids, count, ignore_eos=True, cancel=cancel, request_id=request_id)
        for token in iterator:
            if type(token) is not int or token < 0:
                raise ValueError("PD stream returned an invalid token ID")
            record["token_ids"].append(token)
            record["token_times_s"].append(clock() - started)
            if len(record["token_ids"]) > count:
                raise ValueError("PD stream returned too many tokens")
        if cancel.expired.is_set():
            raise TimeoutError("request deadline expired")
        if len(record["token_ids"]) != count:
            raise ValueError(f"expected {count} tokens, got {len(record['token_ids'])}")
        record["ok"] = True
    except Exception as exc:
        record["error_type"] = "TimeoutError" if cancel.expired.is_set() else type(exc).__name__
        record["error"] = str(exc)
    finally:
        timer.cancel()
        if iterator is not None and hasattr(iterator, "close"):
            try:
                iterator.close()
            except Exception as exc:
                record.update(ok=False, error_type=type(exc).__name__, error=str(exc))
        record.update(token_metrics(record["token_times_s"], clock() - started))
    return record


def worker_health(endpoint, timeout=5):
    from minisgl.disagg.control import Channel, endpoint_address

    with socket.create_connection(endpoint_address(endpoint), timeout=timeout) as sock:
        channel = Channel(sock, timeout)
        channel.send({"op": "health"})
        result = channel.receive()
    if result.get("status") != "ready":
        raise RuntimeError(f"Worker {endpoint} is not ready: {result}")
    return result


def validate_pair(workers):
    p, d = workers
    if [p.get("role"), d.get("role")] != ["prefill", "decode"]:
        raise ValueError("--prefill/--decode must identify one P and one D Worker")
    if p.get("layout") != d.get("layout"):
        raise ValueError("P/D model layouts differ")
    if any(w.get("transfer_mode") != "shm_dram" for w in workers):
        raise ValueError("this checker expects the running shm_dram configuration")
    if not p.get("host_id") or p["host_id"] != d.get("host_id"):
        raise ValueError("P/D host identities differ")
    if not p.get("shm_pool") or p["shm_pool"] != d.get("shm_pool"):
        raise ValueError("P/D relay pools differ")
    shared = [w.get("shared_dram") or {} for w in workers]
    if any(s.get("mode") != "shared_shm" for s in shared):
        raise ValueError("both Workers must enable shared_shm history")
    if any(not s.get(k) for s in shared for k in ("host_id", "pool", "spec", "manifest")):
        raise ValueError("shared history identity is incomplete")
    if any(shared[0].get(k) != shared[1].get(k) for k in ("host_id", "pool", "spec", "manifest")):
        raise ValueError("P/D history identities differ")
    if shared[0]["host_id"] != p["host_id"]:
        raise ValueError("history and Worker host identities differ")
    if d.get("decode_radix_cache"):
        raise ValueError("disable D GPU Radix for this history mechanism check")
    return shared[0]


def read_numa_headers(manifest, *, directory=Path("/dev/shm")):
    """Read slot metadata only, after an idle barrier; no GPU registration or pin."""
    header = struct.Struct("<QQ")
    states = {0: "free_pages", 1: "staged_pages", 2: "ready_pages", 3: "quarantined_pages"}
    result = {}
    for node, slots in sorted(manifest.node_slots.items()):
        path = directory / manifest.segment_name(node)[1:]
        with path.open("rb") as file:
            if os.fstat(file.fileno()).st_size != manifest.segment_bytes(node):
                raise ValueError(f"shared history segment size changed for NUMA {node}")
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as region:
                counts = Counter(
                    header.unpack_from(region, slot * manifest.stride)[1] for slot in range(slots)
                )
        if counts.keys() - states.keys():
            raise ValueError(f"invalid shared slot state on NUMA {node}")
        result[str(node)] = {"capacity_pages": slots, **{v: counts[k] for k, v in states.items()}}
    return result


def cache_evidence(before, after, *, generated_pages, page_size):
    p0, d0 = before["workers"]
    p1, d1 = after["workers"]
    if [w["instance_id"] for w in (p0, d0)] != [w["instance_id"] for w in (p1, d1)]:
        raise ValueError("Worker restarted during the cache experiment")
    keys = ("restored_tokens", "local_hit_tokens", "remote_hit_tokens", "pull_fallbacks")
    delta = {k: p1["dram_cache"].get(k, 0) - p0["dram_cache"].get(k, 0) for k in keys}
    hit_tokens = delta["local_hit_tokens"] + delta["remote_hit_tokens"]
    required = generated_pages * page_size
    return {
        "status": (
            "PASS"
            if required > 0
            and hit_tokens >= required
            and delta["restored_tokens"] >= required
            and delta["pull_fallbacks"] == 0
            else "FAIL"
        ),
        "minimum_decode_generated_tokens": required,
        "prefill_counter_delta": delta,
        "note": "P successfully restored shared pages beyond its original prompt; speed is not evidence.",
    }


class Checker:
    def __init__(self, args, output):
        self.args, self.output = args, output
        self.stop, self.history, self.client = threading.Event(), None, None
        self.run_id = uuid4().hex
        self.report = {
            "status": "RUNNING",
            "run_id": self.run_id,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "timing_scope": "PDClient integer-token stream; excludes HTTP, routing and tokenization",
            "load_mode": "closed loop; failures are counted without retries",
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "phases": {},
        }
        self.records = (output / "requests.jsonl").open("w")

    def snapshot(self):
        return {
            "workers": [worker_health(e) for e in (self.args.prefill, self.args.decode)],
            "directory": self.history.call("health") if self.history is not None else {},
        }

    def idle(self):
        deadline = time.monotonic() + self.args.settle_timeout
        while True:
            snapshot = self.snapshot()
            workers, directory = snapshot["workers"], snapshot["directory"]
            if all(
                w.get("active_requests") == 0 and w.get("protected_tokens") == 0 for w in workers
            ) and not any(directory.get(k, 0) for k in ("staged_pages", "readers")):
                if directory.get("quarantined_pages", 0):
                    raise RuntimeError("shared history contains quarantined pages")
                return snapshot
            if time.monotonic() >= deadline or self.stop.is_set():
                raise TimeoutError("Workers/history did not drain; inspect health snapshots")
            time.sleep(0.1)

    def record(self, record):
        self.records.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records.flush()
        status = "PASS" if record["ok"] else "FAIL"
        print(
            f"[{record['phase']}] {status} {len(record['token_ids'])} tokens "
            f"in {record['elapsed_s']:.3f}s",
            flush=True,
        )
        if not record["ok"]:
            print(f"  {record['error_type']}: {record['error']}", flush=True)
        return record

    def request(self, ids, count, phase):
        return self.record(
            measure(self.client, ids, count, phase=phase, timeout=self.args.timeout, stop=self.stop)
        )

    def prompt(self, label, length):
        # Put the unique request marker before the shared filler to limit unintended reuse.
        text = f"{label}-{self.run_id}: Explain how language model inference works.\n"
        filler = "Prefill processes input tokens and Decode generates new tokens. "
        ids = self.tokenizer.encode(text + filler * (length + 1), add_special_tokens=True)
        if len(ids) < length:
            raise ValueError("could not construct the requested input length")
        return tuple(ids[:length])

    def setup(self):
        from minisgl.disagg.client import PDClient
        from minisgl.disagg.prefix_hash import PrefixHashSpec
        from minisgl.disagg.shared_dram_directory import SharedDramClient
        from minisgl.disagg.shared_dram_pool import SharedDramManifest
        from transformers import AutoTokenizer

        workers = [worker_health(e) for e in (self.args.prefill, self.args.decode)]
        shared = validate_pair(workers)
        self.manifest = SharedDramManifest.from_json(Path(shared["manifest"]).read_text())
        if set(self.manifest.node_slots) != set(self.args.numa_nodes):
            raise ValueError(f"history inventory differs: {sorted(self.manifest.node_slots)}")
        if self.manifest.host_id != shared["host_id"] or self.manifest.name != shared["pool"]:
            raise ValueError("history manifest no longer belongs to the running Workers")
        self.spec = PrefixHashSpec(shared["spec"])
        self.history = SharedDramClient(self.manifest, domain_id=self.spec.domain_id, timeout=5)
        self.client = PDClient(
            self.args.prefill,
            self.args.decode,
            timeout=self.args.timeout,
            max_inflight_requests=max(self.args.concurrency),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.args.model), local_files_only=True, trust_remote_code=False
        )
        self.initial = self.idle()
        self.report["initial_health"] = self.initial
        self.report["history_inventory"] = {
            "nodes": sorted(self.manifest.node_slots),
            "registered_bytes": self.manifest.registered_bytes,
            "capacity_pages": self.manifest.capacity,
            "page_size": self.spec.page_size,
            "physical_residency_rechecked": False,
        }
        context_limit = min(w["max_sequence_tokens"] for w in workers)
        p = self.spec.page_size
        self.cache_input = max(2 * p, math.ceil(self.args.input_tokens / p) * p)
        self.cache_output = max(self.args.output_tokens, 2 * p + 1)
        self.suffix = tuple(
            self.tokenizer.encode("\nContinue the explanation:", add_special_tokens=False)
        )
        if (
            max(
                self.args.input_tokens + self.args.output_tokens,
                self.cache_input + self.cache_output + len(self.suffix) + self.args.output_tokens,
            )
            > context_limit
        ):
            raise ValueError(f"test sequence exceeds Worker context limit {context_limit}")
        if max(self.args.concurrency) > min(w["load"]["running_capacity"] for w in workers):
            raise ValueError("test concurrency exceeds configured Worker request capacity")
        try:
            self.report["checker_git_sha"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            self.report["checker_git_sha"] = None

    def http_smoke(self):
        if self.args.skip_http:
            self.report["phases"]["http"] = {"status": "SKIPPED"}
            return
        body = {
            "model": str(self.args.model),
            "prompt": "Explain Prefill and Decode briefly.",
            "temperature": 0,
            "max_tokens": self.args.output_tokens,
            "ignore_eos": True,
            "stream": False,
        }
        request = Request(
            self.args.gateway_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with build_opener(ProxyHandler({})).open(
                request, timeout=self.args.timeout
            ) as response:
                result = json.load(response)
            if result["usage"]["completion_tokens"] != self.args.output_tokens:
                raise ValueError("HTTP output token count differs from request")
            if (
                not result.get("model")
                or Path(result["model"]).resolve() != self.args.model.resolve()
            ):
                raise ValueError("gateway serves a different model path")
            if result["choices"][0]["finish_reason"] != "length":
                raise ValueError("HTTP request did not finish at the requested length")
            phase = {"status": "PASS", "response": result}
        except Exception as exc:
            detail = exc.read().decode(errors="replace") if isinstance(exc, HTTPError) else str(exc)
            phase = {"status": "FAIL", "error_type": type(exc).__name__, "error": detail}
        phase["elapsed_s"] = time.perf_counter() - started
        self.report["phases"]["http"] = phase
        print(f"[http] {phase['status']}", flush=True)
        self.idle()

    def cache_check(self):
        from minisgl.disagg.prefix_hash import prepare_prefix

        first_before = self.idle()
        base = self.prompt("history-seed", self.cache_input)
        first = self.request(base, self.cache_output, "history_seed")
        if not first["ok"]:
            raise RuntimeError(f"history seed request failed: {first.get('error')}")
        after_seed = self.idle()
        computed = base + tuple(first["token_ids"][:-1])  # Last sampled token has no KV yet.
        hashes = tuple(prepare_prefix(computed, self.spec).digests())
        located = self.history.lookup_prefix(hashes)
        generated_pages = len(hashes) - len(base) // self.spec.page_size
        seed_evidence = {
            "status": "FAIL",
            "seed_request_id": first["request_id"],
            "expected_ready_prefix_pages": len(hashes),
            "ready_prefix_pages": len(located),
            "decode_generated_pages": generated_pages,
            "page_locations": [
                {"page_index": i, "numa_id": page["numa_id"]} for i, page in enumerate(located)
            ],
        }
        self.report["phases"]["history"] = seed_evidence
        if len(located) != len(hashes) or generated_pages < 1:
            raise RuntimeError(
                "Decode-generated full pages were not published as a contiguous READY prefix: "
                f"{len(located)}/{len(hashes)} pages"
            )
        d0, d1 = first_before["workers"][1]["dram_cache"], after_seed["workers"][1]["dram_cache"]
        written = d1.get("offloaded_tokens", 0) - d0.get("offloaded_tokens", 0)
        if written < generated_pages * self.spec.page_size:
            raise RuntimeError("D did not report enough completed history D2H copies")
        followup = base + tuple(first["token_ids"]) + self.suffix
        before_restore = self.idle()
        second = self.request(followup, self.args.output_tokens, "history_restore")
        after_restore = self.idle()
        phase = cache_evidence(
            before_restore,
            after_restore,
            generated_pages=generated_pages,
            page_size=self.spec.page_size,
        )
        phase = {**seed_evidence, **phase}
        phase.update(
            {
                "restore_request_id": second["request_id"],
                "decode_offloaded_tokens_delta": written,
            }
        )
        replay = self.request(followup, self.args.output_tokens, "history_replay")
        self.idle()
        phase["greedy_replay_equal"] = (
            second["ok"] and replay["ok"] and second["token_ids"] == replay["token_ids"]
        )
        if not second["ok"] or not phase["greedy_replay_equal"]:
            phase["status"] = "FAIL"
        phase["correctness_scope"] = (
            "shared recovery counters and greedy replay; not an independent Unified oracle"
        )
        self.report["phases"]["history"] = phase
        print(
            f"[history] {phase['status']}: P counter delta {phase['prefill_counter_delta']}",
            flush=True,
        )

    def batch(self, concurrency, count, phase):
        prompts = [self.prompt(f"{phase}-{i}", self.args.input_tokens) for i in range(count)]
        records = []
        executor = ThreadPoolExecutor(max_workers=concurrency)
        started = time.perf_counter()
        try:
            futures = [
                executor.submit(
                    measure,
                    self.client,
                    ids,
                    self.args.output_tokens,
                    phase=phase,
                    timeout=self.args.timeout,
                    stop=self.stop,
                )
                for ids in prompts
            ]
            for future in as_completed(futures):
                records.append(self.record(future.result()))
        except BaseException:
            self.stop.set()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        return summarize(records, time.perf_counter() - started)

    def performance(self):
        phases = self.report["phases"]
        for concurrency in self.args.concurrency:
            self.idle()
            warmup = self.batch(
                concurrency, concurrency * self.args.warmup_rounds, f"warmup_c{concurrency}"
            )
            self.idle()
            phases[f"warmup_c{concurrency}"] = {
                "status": "PASS" if not warmup["failed"] else "FAIL",
                **warmup,
            }
            before = self.snapshot()
            measured = self.batch(concurrency, self.args.requests, f"measured_c{concurrency}")
            after = self.idle()
            phases[f"concurrency_{concurrency}"] = {
                "status": "PASS" if not measured["failed"] else "FAIL",
                **measured,
                "before_health": before,
                "after_health": after,
            }

    def finish_checks(self):
        final = self.idle()
        self.report["final_health"] = final
        failures = []
        for before, after in zip(self.initial["workers"], final["workers"]):
            for field in ("instance_id", "free_rows", "num_pages"):
                if before[field] != after[field]:
                    failures.append(f"{after['worker_id']}: {field} changed")
            for key in ("copy_failed_pages", "pull_fallbacks"):
                if after["dram_cache"].get(key, 0) != before["dram_cache"].get(key, 0):
                    failures.append(f"{after['worker_id']}: {key} increased")
            before_bytes = before["transfer"].get("shm", {}).get("registered_bytes")
            if after["transfer"].get("shm", {}).get("registered_bytes") != before_bytes:
                failures.append(f"{after['worker_id']}: relay registration changed")
        self.report["phases"]["resources"] = {
            "status": "FAIL" if failures else "PASS",
            "errors": failures,
            "note": "free GPU pages may decrease because evictable Radix prefixes are retained",
        }
        nodes = read_numa_headers(self.manifest)
        directory = self.history.call("health")
        stable = all(
            sum(n[k] for n in nodes.values()) == directory[k]
            for k in ("ready_pages", "staged_pages", "quarantined_pages")
        )
        used = [int(n) for n, counts in nodes.items() if counts["ready_pages"] > 0]
        all_used = set(used) == set(self.manifest.node_slots)
        self.report["phases"]["numa"] = {
            "status": (
                "FAIL"
                if not stable or (not all_used and self.args.require_all_numa_used)
                else ("PASS" if all_used else "PARTIAL")
            ),
            "configured_nodes": sorted(self.manifest.node_slots),
            "ready_nodes": used,
            "all_nodes_have_ready_pages": all_used,
            "nodes": nodes,
            "directory_counts_match": stable,
            "scope": "quiescent logical slot occupancy; not a fresh physical-page residency test",
        }

    def run(self):
        self.setup()
        self.http_smoke()
        if self.report["phases"]["http"]["status"] == "FAIL":
            raise RuntimeError(f"HTTP smoke failed: {self.report['phases']['http'].get('error')}")
        self.cache_check()
        self.performance()
        self.finish_checks()
        self.report["status"] = (
            "FAIL" if any(p["status"] == "FAIL" for p in self.report["phases"].values()) else "PASS"
        )

    def close(self):
        self.stop.set()
        errors = []
        for resource in (self.client, self.history):
            if resource is not None:
                try:
                    if resource is self.history:
                        resource.close(
                            drained=True
                        )  # This observer never pins or transfers payload.
                    else:
                        resource.close()
                except Exception as exc:
                    errors.append(str(exc))
        self.records.close()
        if errors:
            self.report.update(status="FAIL", cleanup_errors=errors)


def write_report(report, output):
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = [
        f"# Running P/D acceptance: {report['status']}",
        "",
        report["timing_scope"],
        "",
        "| Phase | Status |",
        "|---|---|",
    ]
    for name, phase in report["phases"].items():
        lines.append(f"| {name} | {phase['status']} |")
    lines += [
        "",
        "Latency quantiles use successful requests; all failures remain in the denominator.",
        "",
        "| Concurrency | OK / total | TTFT P50/P95 ms | TPOT P50/P95 ms | First gap P95 ms | E2E P95 ms | Output tokens/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, phase in report["phases"].items():
        if name.startswith("concurrency_"):

            def pair(key):
                return "/".join(
                    "n/a" if phase[key][q] is None else f"{1000*phase[key][q]:.2f}"
                    for q in ("p50", "p95")
                )

            def p95(key):
                value = phase[key]["p95"]
                return "n/a" if value is None else f"{1000 * value:.2f}"

            lines.append(
                f"| {name.split('_')[-1]} | {phase['successful']}/{phase['attempted']} | "
                f"{pair('ttft_s')} | {pair('tpot_s')} | "
                f"{p95('first_decode_gap_s')} | {p95('elapsed_s')} | "
                f"{phase['successful_output_tokens_per_second']:.2f} |"
            )
    history = report["phases"].get("history")
    if history:
        delta = history.get("prefill_counter_delta", {})
        lines += [
            "",
            f"History: D offloaded {history.get('decode_offloaded_tokens_delta', 'n/a')} tokens; "
            f"P restored {delta.get('restored_tokens', 'n/a')} tokens "
            f"(local hits {delta.get('local_hit_tokens', 'n/a')}, "
            f"remote hits {delta.get('remote_hit_tokens', 'n/a')}).",
        ]
    numa = report["phases"].get("numa")
    if numa:
        lines += [
            "",
            f"Configured NUMA nodes: {numa['configured_nodes']}; READY nodes: {numa['ready_nodes']}.",
            "Low-volume traffic need not fill every node. Occupancy does not measure physical residency.",
            "",
            "| NUMA | Capacity pages | READY | FREE |",
            "|---|---|---|---|",
        ]
        for node, counts in numa["nodes"].items():
            lines.append(
                f"| {node} | {counts['capacity_pages']} | {counts['ready_pages']} | "
                f"{counts['free_pages']} |"
            )
    if report.get("error"):
        lines += ["", f"Error: {report['error']}"]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local model directory used by the running gateway",
    )
    p.add_argument("--prefill", default="127.0.0.1:1919")
    p.add_argument("--decode", default="127.0.0.1:1921")
    p.add_argument("--gateway-url", default="http://127.0.0.1:1940")
    p.add_argument("--skip-http", action="store_true")
    p.add_argument("--numa-nodes", default="0,1,2,3,4,5,6,7")
    p.add_argument("--require-all-numa-used", action="store_true")
    p.add_argument("--input-tokens", type=int, default=256)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument(
        "--requests", type=int, default=8, help="Measured requests per concurrency level"
    )
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    p.add_argument(
        "--warmup-rounds", type=int, default=1, help="Warmup requests = rounds * concurrency"
    )
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--settle-timeout", type=float, default=30)
    p.add_argument(
        "--output-dir", type=Path, help="New directory; default: a unique directory in /tmp"
    )
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if any(
        n < 1
        for n in [
            args.input_tokens,
            args.output_tokens,
            args.requests,
            args.warmup_rounds,
            *args.concurrency,
        ]
    ) or any(not math.isfinite(t) or t <= 0 for t in (args.timeout, args.settle_timeout)):
        p.error("lengths, counts, concurrency and timeouts must be positive")
    if len(set(args.concurrency)) != len(args.concurrency) or max(args.concurrency) > args.requests:
        p.error("concurrency values must be distinct and not exceed --requests")
    try:
        args.numa_nodes = sorted({int(n) for n in args.numa_nodes.split(",")})
        if not args.numa_nodes or args.numa_nodes[0] < 0:
            raise ValueError
    except ValueError:
        p.error("--numa-nodes must contain nonnegative node IDs")
    output = args.output_dir or Path(tempfile.mkdtemp(prefix="minisgl-running-pd-"))
    if args.output_dir:
        output.mkdir(parents=True, exist_ok=False)
    output = output.resolve()
    checker = Checker(args, output)
    print(f"Reports: {output}", flush=True)
    try:
        checker.run()
    except (Exception, KeyboardInterrupt) as exc:
        checker.stop.set()
        checker.report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        (output / "error.log").write_text(traceback.format_exc())
    finally:
        checker.close()
        write_report(checker.report, output)
    print(f"Result: {checker.report['status']}; see {output / 'report.md'}", flush=True)
    return 0 if checker.report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
