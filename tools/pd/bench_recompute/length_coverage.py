"""Frozen length/coverage cells and validity checks; no model or CUDA imports."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from tools.pd.bench_ab.common import token_digest
from tools.pd.bench_recompute.system_workload import SystemCase, load_system_cases

LENGTHS = (1024, 2048, 4096, 8192)
COVERAGES = ("0", "0.25", "0.5", "0.75")
RESOURCES = {
    "output_tokens": 64, "concurrency": 1, "ratio": 0.15, "check_layer": 1,
    "page_tokens": 16, "gpu_pages": 1024, "max_seq_len": 9216,
    "prefill_tokens": 8192, "recompute_batch_tokens": 8192,
    "recompute_max_batch_size": 4, "workspace_mib": 512, "dram_bytes": 32 * 1024**3,
    "handoff_pin_fraction": 0.5, "batch_wait_ms": 2, "request_rows": 16,
    "kv_bytes_per_token": 144 * 1024,
}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def implementation_fingerprint():
    root = Path(__file__).resolve().parents[3]
    paths = sorted([*(root / "python/minisgl").rglob("*.py"),
                    *(root / "tools/pd/bench_recompute").glob("*.py"),
                    *(root / "tools/pd/bench_ab").glob("*.py")])
    files = {str(p.relative_to(root)): digest(p.read_bytes()) for p in paths}
    return files, digest(json.dumps(files, sort_keys=True).encode())


def identity(manifest):
    return "lc-" + digest(encoded({k: v for k, v in manifest.items()
                                   if k != "experiment_id"}))[:24]


def cell_name(n, h):
    return f"n{n}-h{h}"


def content_starts(contents, target):
    starts, end = [], 0
    for pos in range(0, len(target) - 255, 16):
        if pos >= end and tuple(target[pos:pos + 256]) in contents:
            starts.append(pos)
            end = pos + 256
    return tuple(starts)


def validate_history(cases, warmups):
    """Include even future exact targets: their registration cannot add hidden hits."""
    all_cases = [*cases, *warmups]
    sources = set(c.source_token_ids for c in all_cases)
    prompts = [c.input_token_ids for c in all_cases]
    prefixes = [p[:16] for p in prompts]
    if len(set(prompts)) != len(prompts) or len(set(prefixes)) != len(prefixes):
        raise ValueError("held-out and formal targets need distinct prompts and first pages")
    if any(p in {s[:16] for s in sources} for p in prefixes):
        raise ValueError("target first page equals a source prefix")
    for c in all_cases:
        # A target's own newly registered blocks must not count as available to itself.
        others = {source[p:p + 256] for source in sources
                  for p in range(0, len(source) - 255, 256)}
        others.update(o.input_token_ids[p:p + 256] for o in all_cases if o is not c
                      for p in range(0, len(o.input_token_ids) - 255, 256))
        expected = tuple(sorted(dst + off for _, dst, size in c.matches
                                for off in range(0, size, 256)))
        if content_starts(others, c.input_token_ids) != expected:
            raise ValueError(f"{c.case_id}: hidden coverage from exact warmup/targets")
        blocks = [src + off for src, _, size in c.matches for off in range(0, size, 256)]
        if len(set(blocks)) != len(blocks):
            raise ValueError("one target cannot repeat a source block")
        if any(dst < 16 or dst + size >= len(c.input_token_ids) for _, dst, size in c.matches):
            raise ValueError("independent first page and miss tail are required")


def retention_bytes(n, formal, warmup):
    # Include generated KV conservatively even though REQUEST_ONLY outputs are not retained.
    tokens = 8192 + (formal + warmup) * (n + RESOURCES["output_tokens"])
    return tokens * RESOURCES["kv_bytes_per_token"]


def make_bundle(tokenizer, lengths=LENGTHS, coverages=COVERAGES, *, seed=20261129,
                targets=16, warmups=8):
    import random

    if (type(seed) is not int or type(targets) is not int or not 1 <= targets <= 4096
            or type(warmups) is not int or not 1 <= warmups <= 4096):
        raise ValueError("integer seed and positive target/warmup counts required")
    lengths = tuple(lengths)
    if (not lengths or len(set(lengths)) != len(lengths)
            or any(type(n) is not int or not 512 <= n <= 8192 or n % 256 for n in lengths)):
        raise ValueError("distinct lengths must be multiples of 256 in [512,8192]")
    coverages = tuple(Fraction(str(c)) for c in coverages)
    if not coverages or len(set(coverages)) != len(coverages) or any(c < 0 or c >= 1 for c in coverages):
        raise ValueError("distinct coverage fractions in [0,1) required")
    for n in lengths:
        if retention_bytes(n, targets, warmups) >= RESOURCES["dram_bytes"]:
            raise ValueError("retained KV upper bound exceeds the fixed 32 GiB pool")
        for c in coverages:
            h = n * c
            if h.denominator != 1 or h % 256 or h + 16 >= n:
                raise ValueError(f"length {n} cannot realize exact coverage {c} with 256-token blocks")
    text = ("Inference systems manage memory pages, requests, queues, model attention, archives, "
            "latency and token sequences. Scientists compare independent experiments across computers.")
    pool = sorted(set(tokenizer.encode(text, add_special_tokens=False)) - set(tokenizer.all_special_ids))
    if len(pool) < 16 or any(type(t) is not int or not 0 <= t < 2**31 for t in pool):
        raise ValueError("local tokenizer needs at least 16 ordinary int32 token IDs")

    def rng(label):
        return random.Random(int.from_bytes(hashlib.sha256(f"{seed}/{label}".encode()).digest(), "big"))

    source = rng("source").choices(pool, k=8192)
    if len({tuple(source[i:i + 256]) for i in range(0, 8192, 256)}) != 32:
        raise ValueError("source blocks are not distinct; choose a different seed")
    files, cells = {}, []
    for n in lengths:
        families = {}
        for role, count in (("formal", targets), ("warmup", warmups)):
            for index in range(count):
                label = f"{n}/{role}/{index}"
                order = list(range(32))
                rng(label + "/blocks").shuffle(order)
                families[role, index] = rng(label + "/miss").choices(pool, k=n), order
        for c in coverages:
            h = int(n * c)
            cid, raw_roles, loaded_roles = cell_name(n, h), {}, {}
            for role, count in (("formal", targets), ("warmup", warmups)):
                rows, objects = [], []
                for index in range(count):
                    base, order = families[role, index]
                    target, matches = list(base), []
                    for slot, block in enumerate(order[:h // 256]):
                        src, dst = block * 256, 16 + slot * 256
                        target[dst:dst + 256] = source[src:src + 256]
                        matches.append({"source_start": src, "target_start": dst, "length": 256})
                    row = {"id": f"{cid}-{role}-{index:04d}", "purpose": "synthetic",
                           "cohort": "nonprefix" if h else "nohit", "source_token_ids": source,
                           "input_token_ids": target, "matches": matches}
                    rows.append(row)
                    objects.append(SystemCase(row["id"], tuple(source), tuple(target),
                        tuple((m["source_start"], m["target_start"], m["length"]) for m in matches),
                        cohort=row["cohort"]))
                raw_roles[role], loaded_roles[role] = rows, objects
            validate_history(loaded_roles["formal"], loaded_roles["warmup"])
            cell = {"cell_id": cid, "input_tokens": n, "hit_tokens": h,
                    "coverage": float(c), "target_count": targets, "warmup_count": warmups,
                    "retained_kv_upper_bytes": retention_bytes(n, targets, warmups)}
            for role in ("formal", "warmup"):
                name = f"{cid}-{role}.jsonl"
                data = b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                                 + "\n").encode() for row in raw_roles[role])
                files[name] = data
                cell[role] = {"file": name, "sha256": digest(data)}
            cells.append(cell)
    manifest = {"schema_version": 1, "kind": "length_coverage", "seed": seed,
                "source_tokens": 8192, "source_sha256": token_digest(source),
                "resources": dict(RESOURCES), "cells": cells}
    manifest["experiment_id"] = identity(manifest)
    return manifest, files


def write_bundle(path, manifest, files):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (path / name).open("xb") as handle:
            handle.write(data)
    with (path / "manifest.json").open("xb") as handle:
        handle.write(encoded(manifest))
    return path / "manifest.json"


def load_manifest(path):
    data = Path(path).read_bytes()
    manifest = json.loads(data)
    fields = {"schema_version", "kind", "seed", "source_tokens", "source_sha256",
              "resources", "cells", "experiment_id"}
    if (not isinstance(manifest, dict) or set(manifest) != fields
            or manifest["schema_version"] != 1 or manifest["kind"] != "length_coverage"
            or manifest["resources"] != RESOURCES or manifest["source_tokens"] != 8192
            or manifest["experiment_id"] != identity(manifest)):
        raise ValueError("invalid length/coverage manifest or fixed resource configuration")
    seen = set()
    for cell in manifest["cells"]:
        n, h, cid = cell["input_tokens"], cell["hit_tokens"], cell["cell_id"]
        if (type(n) is not int or type(h) is not int or not 512 <= n <= 8192 or n % 256
                or not 0 <= h < n - 16 or h % 256 or cid != cell_name(n, h) or cid in seen
                or cell["coverage"] != h / n):
            raise ValueError("invalid or duplicate length/coverage cell")
        seen.add(cid)
    if not seen:
        raise ValueError("empty length/coverage manifest")
    return manifest, digest(data)


def cell_file(path, entry):
    name = entry["file"]
    if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
        raise ValueError("cell files must be sibling basenames")
    target = Path(path).resolve().parent / name
    if digest(target.read_bytes()) != entry["sha256"]:
        raise ValueError(f"cell workload hash mismatch: {name}")
    return target


def load_cell(path, cell_id):
    manifest, sha = load_manifest(path)
    cell = next((c for c in manifest["cells"] if c["cell_id"] == cell_id), None)
    if cell is None:
        raise ValueError(f"unknown cell_id: {cell_id}")
    formal, warmup = (load_system_cases(cell_file(path, cell[role])) for role in ("formal", "warmup"))
    for role, cases, count in (("formal", formal, cell["target_count"]),
                               ("warmup", warmup, cell["warmup_count"])):
        if type(count) is not int or count < 1 or len(cases) != count:
            raise ValueError(f"{role} target count mismatch")
        for case in cases:
            if (len(case.input_token_ids) != cell["input_tokens"]
                    or case.expected_matched_tokens != cell["hit_tokens"]
                    or len(case.source_token_ids) != 8192
                    or token_digest(case.source_token_ids) != manifest["source_sha256"]
                    or case.purpose != "synthetic" or case.cohort != ("nonprefix" if cell["hit_tokens"] else "nohit")):
                raise ValueError("cell content, N/H or fixed source mismatch")
    if len(set(c.case_id for c in [*formal, *warmup])) != len(formal) + len(warmup):
        raise ValueError("warmup and formal identities overlap")
    bound = retention_bytes(cell["input_tokens"], len(formal), len(warmup))
    if bound != cell["retained_kv_upper_bytes"] or bound >= RESOURCES["dram_bytes"]:
        raise ValueError("cell retained KV bound exceeds fixed pool")
    validate_history(formal, warmup)
    return manifest, sha, cell, formal, warmup


def prepare_run(args, cases):
    path, cid = getattr(args, "experiment_manifest", None), getattr(args, "cell_id", None)
    if not path and not cid:
        return None, []
    if not path or not cid:
        raise ValueError("--experiment-manifest and --cell-id must be supplied together")
    manifest, sha, cell, formal, warmups = load_cell(path, cid)
    if cases != formal:
        raise ValueError("--workload does not match the frozen formal cell")
    if (args.allow_warm_cache or args.allow_repeat_targets or args.load_kind != "closed_loop"
            or args.concurrency != 1 or args.output_tokens != 64 or args.ratio != .15
            or args.check_layer != 1 or args.seed != manifest["seed"]):
        raise ValueError("length/coverage run requires frozen c1/r.15/layer1/64/source-only settings")
    args.experiment_id, args.experiment_sha256 = manifest["experiment_id"], sha
    if not getattr(args, "experiment_phase", None):
        args.experiment_phase = args.mode
    if ((args.experiment_phase in ("r1_gate", "diagnostic") and args.mode != args.experiment_phase)
            or (args.experiment_phase in ("measure", "pilot", "mechanism") and args.mode != "measure")
            or (args.experiment_phase == "mechanism" and (args.group != "b" or args.b_strategy != "accurate"))):
        raise ValueError("experiment phase and execution mode/strategy disagree")
    if args.group == "b" and args.b_strategy == "accurate" and args.experiment_phase != "mechanism":
        raise ValueError("length/coverage accurate control belongs to the mechanism phase")
    args.warmup = len(warmups)
    args.warmup_kind = "held_out_same_shape"
    return cell, warmups


def request_observation(record):
    meta = record.get("metadata", {})
    diag = meta.get("diagnostics") or {}
    metrics = diag.get("metrics", {})
    return {"input_tokens": record["input_tokens"],
            "target_hit_tokens": record["expected_matched_tokens"],
            "target_coverage": record["expected_coverage"],
            "matched_tokens": metrics.get("matched_tokens"),
            "selected_tokens": metrics.get("selected_tokens"),
            "p_batch_size": metrics.get("batch_size"),
            "p_batch_sequence": metrics.get("batch_sequence"),
            "fallback": (meta.get("handoff_version") == 1
                         if record.get("execution_strategy") == "selective" and meta else None),
            "fallback_reason": diag.get("fallback_reason"),
            "copy_payloads": {name: meta.get("copy_payloads", {}).get(name) for name in
                              ("fragment_restore", "exact_prefix_restore", "prefill_offload", "decode_install")},
            "p_memory_numa_id": meta.get("p_memory_numa_id"),
            "d_memory_numa_id": meta.get("d_memory_numa_id"),
            "logical_kv_bytes": meta.get("logical_kv_bytes"),
            "service_wall_ms": diag.get("timings", {}),
            "copy_scope": "completed KV payload bytes; excludes GPU staging copies and headers; absent fields unknown"}


def validate_cell_health(health, group):
    if group == "a":
        workers = health.get("backends", [])
        if any(w.get("requested_num_pages") != 1024 or w.get("max_seq_len") != 9216
               for w in workers):
            raise ValueError("A length/coverage KV/context budget mismatch")
        return
    if health.get("max_seq_len") != 9216:
        raise ValueError("B frontend length/coverage context mismatch")
    for w in health.get("workers", []):
        # worker.py reserves the sparse workspace on P only; enabled D reports zero.
        workspace = 512 * 1024**2 if w.get("role") == "prefill" else 0
        if (w.get("num_pages") != 1024 or w.get("max_sequence_tokens") != 9216
                or w.get("free_rows") != 16 or w.get("transfer_mode") != "shared_pool_handoff"
                or w.get("recompute_workspace_bytes") != workspace
                or w.get("recompute_batch_limits") != {"max_batch_size": 4, "batch_tokens": 8192}
                or w.get("layout", {}).get("page_size") != 16):
            raise ValueError("B length/coverage fixed resource budget mismatch")
    if not health.get("directory", {}).get("fragment_index", {}).get("enabled"):
        raise ValueError("B accurate and selective controls both require enabled fragment support")
    if (health.get("directory", {}).get("mode") != "shared_shm"
            or not any(w.get("role") == "decode" and w.get("decode_radix_cache") is True
                       for w in health.get("workers", []))):
        raise ValueError("B requires shared_shm and enabled D Radix")


def validate_run(records, before, start, after, *, group, strategy, expected_count):
    reasons = []
    selected = [r for r in records if r["phase"] in ("measure", "diagnostic", "r1_gate")]
    if len(selected) != expected_count or any(not r["ok"] for r in selected):
        reasons.append("missing or unsuccessful planned targets")
    if group == "b":
        for r in [*selected, *(r for r in records if r["phase"] == "warmup")]:
            meta = r.get("metadata", {})
            actual = (meta.get("diagnostics") or {}).get("metrics", {}).get("matched_tokens")
            h = r["expected_matched_tokens"]
            if strategy == "accurate" or h == 0:
                good = meta.get("handoff_version") == 1 and meta.get("cache_policy") == "EXACT"
                if strategy != "accurate" and actual != 0:
                    good = False  # Unknown is not zero coverage.
            else:
                good = (meta.get("handoff_version") == 2 and meta.get("cache_policy") == "REQUEST_ONLY"
                        and type(actual) is int and actual == h)
                metrics = (meta.get("diagnostics") or {}).get("metrics", {})
                ratio = 1 if r["phase"] == "r1_gate" else .15
                # Warmup records deliberately clear ratio, but retain the actual policy in metadata.
                if r["phase"] == "warmup" and any(x["phase"] == "r1_gate" for x in selected):
                    ratio = 1
                expected_selected = r["input_tokens"] - h + int(h * ratio)
                good = (good and type(metrics.get("batch_size")) is int and metrics["batch_size"] == 1
                        and metrics.get("selected_tokens") == expected_selected)
            if not good:
                reasons.append(f"{r['case_id']}: actual handoff/coverage differs from plan")
        if not all(isinstance(h, dict) for h in (before, start, after)):
            reasons.append("lifecycle health unavailable")
        else:
            first = [(w.get("role"), w.get("instance_id")) for w in before.get("workers", [])]
            last = [(w.get("role"), w.get("instance_id")) for w in after.get("workers", [])]
            if len(first) != 2 or first != last or not all(i for _, i in first):
                reasons.append("Worker identity changed or unavailable")
            for w in after.get("workers", []):
                if any(w.get(k) != 0 for k in ("active_requests", "queued_requests", "installing_requests", "protected_tokens")):
                    reasons.append("Worker contexts did not drain")
            directory = after.get("directory", {})
            for key in ("readers", "active_handoffs", "handoff_reserved_pages", "temporary_pages",
                        "fragment_source_reserved_pages", "fragment_source_refs", "active_fragment_grants",
                        "staged_pages", "quarantined_pages"):
                if directory.get(key) != 0:
                    reasons.append(f"directory {key} did not drain or is unknown")
            for key in ("query_truncations", "invalidations", "evictions"):
                a = start.get("directory", {}).get("fragment_index", {}).get(key)
                b = directory.get("fragment_index", {}).get(key)
                if type(a) is not int or type(b) is not int or a != b:
                    reasons.append(f"source index {key} changed or is unknown")
    elif group == "a":
        first = (before or {}).get("backends", [])
        last = (after or {}).get("backends", [])
        pids = [w.get("scheduler_pid") for w in first]
        if (len(pids) != 2 or not all(type(pid) is int for pid in pids)
                or pids != [w.get("scheduler_pid") for w in last]
                or any(w.get("active_requests") != 0 for w in last)):
            reasons.append("A Worker process identity changed or did not drain")
    return {"status": "CONTROLLED_COVERAGE_NOT_ACHIEVED" if reasons else "VALID",
            "reasons": sorted(set(reasons)), "planned_requests": expected_count,
            "observed_requests": len(selected), "quality_gate": "UNASSESSED",
            "meaning": "content/path/lifecycle validity only; not task quality or performance acceptance"}
