#!/usr/bin/env python3
"""Plan or run the B0/B1/B2 1K–4K continuation, keeping retry04/05 read-only."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from copy import copy
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.pd.bench_recompute import run_length_coverage as driver  # noqa: E402
from tools.pd.bench_recompute.length_coverage import (  # noqa: E402
    digest,
    encoded,
    implementation_fingerprint,
    load_manifest,
)
from tools.pd.bench_recompute.matrix import CELLS, audit, build_plan, key  # noqa: E402
from tools.pd.bench_recompute.matrix_report import csv_file, save_report, write  # noqa: E402
from tools.pd.bench_recompute.report_length_coverage import read_runs  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--history-root", type=Path, default=REPO / "实验结果/length-coverage-20261210-01"
    )
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model-path", type=Path, default=Path("/root/fshare/models/Qwen/Qwen3-8B"))
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--execute", action="store_true", help="Start services and run pending jobs"
    )
    action.add_argument(
        "--preflight-only", action="store_true", help="Probe resources without services"
    )
    action.add_argument(
        "--report-only", action="store_true", help="Reaudit an existing matrix directory"
    )
    p.add_argument(
        "--resume", action="store_true", help="Continue --execute in an existing directory"
    )
    p.add_argument("--max-jobs", type=int, help="Pause after N additional validated jobs")
    driver.add_runtime_arguments(p)
    p.set_defaults(
        phase="matrix",
        repeats=3,
        prefill_cpus=None,
        decode_cpus=None,
        frontend_cpus=None,
        prefill_cpu_numa_node=None,
        decode_cpu_numa_node=None,
    )
    return p


def placement(args):
    """Choose 3+3 CPU cores on separate nodes and two frontend cores unless overridden."""
    allowed = set(os.sched_getaffinity(0))
    nodes = {
        int(p.parent.name[4:]): driver.cpus(p.read_text().strip()) & allowed
        for p in Path("/sys/devices/system/node").glob("node[0-9]*/cpulist")
    }
    worker_nodes = set()
    masks = {
        role: driver.cpus(value)
        for role in ("prefill", "decode", "frontend")
        if (value := getattr(args, role + "_cpus"))
    }
    remaining = allowed.difference(*masks.values())
    # Resolve explicit bindings before auto placement can consume their nodes.
    roles = sorted(
        ("prefill", "decode"),
        key=lambda r: r not in masks and getattr(args, r + "_cpu_numa_node") is None,
    )
    for role in roles:
        node = getattr(args, role + "_cpu_numa_node")
        candidates = [
            n
            for n, cores in nodes.items()
            if n not in worker_nodes
            and (node is None or n == node)
            and (masks[role] <= cores if role in masks else len(cores & remaining) >= 3)
        ]
        if not candidates:
            raise ValueError(f"cannot place {role} on a distinct NUMA node, check CPU masks")
        node = min(candidates, key=lambda n: (-len(nodes[n] & remaining), n))
        worker_nodes.add(node)
        setattr(args, role + "_cpu_numa_node", node)
        if role not in masks:
            masks[role] = set(sorted(nodes[node] & remaining)[:3])
            remaining -= masks[role]
    if "frontend" not in masks:
        if len(remaining) < 2:
            raise ValueError("two available frontend cores required for automatic placement")
        masks["frontend"] = set(sorted(remaining)[:2])
    for role, mask in masks.items():
        setattr(args, role + "_cpus", ",".join(map(str, sorted(mask))))
    driver.validate_runtime_options(args)


def preflight(args, plan, path):
    probe = copy(args)
    probe.output_dir = path
    state = driver.preflight(probe)
    model = {k: v for k, v in state["model_geometry"].items() if k != "model_path"}
    if model != plan["expected_model"]:
        raise ValueError("model configuration or weight inventory differs from retry05")


def cohort(state, run):
    workers = {w["role"]: w for w in run["health_before"]["workers"]}
    hardware = []
    for role, gpu in zip(("prefill", "decode"), state["gpus"], strict=True):
        worker = workers[role]
        if (
            worker["device"]["uuid"].removeprefix("GPU-") != gpu["uuid"].removeprefix("GPU-")
            or str(worker["numa_id"]) != gpu["gpu_memory_numa_node"]
            or worker["recompute_profile_enabled"]
        ):
            raise ValueError(f"unexpected {role} device, NUMA node or profiling mode")
        hardware.append(
            {
                k: gpu[k]
                for k in (
                    "uuid",
                    "memory.total",
                    "power.limit",
                    "driver_version",
                    "gpu_memory_numa_node",
                    "pci.bus_id",
                )
            }
        )
    stable = {k: state[k] for k in ("cpu_masks", "model_geometry", "versions")}
    return "new-" + digest(encoded({**stable, "gpus": hardware}))[:16]


def make_job(args, item, cell, directory):
    params = copy(args)
    params.phase = item["experiment_phase"]
    commands = driver.commands(
        params,
        cell,
        group="b",
        strategy=item["b_strategy"],
        repeat=item["repeat"],
        directory=directory,
    )
    # execute_job uses the target count (including gates) for its client deadline.
    return {
        "job_id": item["output_subdirectory"],
        "directory": str(directory),
        "group": "b",
        "formal_requests": cell["target_count"],
        "commands": commands,
    }


def load_attempt(args, plan, item, path):
    service = path / "service"
    job = json.loads((service / "job.json").read_text())
    if job["status"] != "COMPLETE" or job["job_id"] != item["output_subdirectory"]:
        raise ValueError(f"failed or wrong job in {service}")
    raw = service / "run/samples.jsonl"
    (run,) = read_runs([raw], args.manifest)
    order = plan["case_order_per_cell_repeat"][f"{item['cell_id']}/repeat{item['repeat']}"]
    audit(run, item, plan["implementation_sha256"], order)
    run["cohort"] = cohort(json.loads((path / "preflight.json").read_text()), run)
    receipt = {
        "run_id": run["run_id"],
        "cohort": run["cohort"],
        "samples_sha256": digest(raw.read_bytes()),
    }
    return run, receipt


def accepted(args, plan, item):
    parent = args.output_dir / item["output_subdirectory"]
    receipts = list(parent.glob("attempt-*/accepted.json"))
    if len(receipts) > 1:
        raise ValueError(f"duplicate accepted attempts in {parent}")
    if not receipts:
        # A crash may occur after the owned processes drained but before the
        # receipt was written. Recover only complete, independently valid jobs.
        for job in sorted(parent.glob("attempt-*/service/job.json"), reverse=True):
            path = job.parent.parent
            if (path / "failure.json").exists():
                continue
            try:
                run, receipt = load_attempt(args, plan, item, path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if not args.report_only:
                write(path / "accepted.json", receipt)
            return run
        return None
    (receipt,) = receipts
    run, actual = load_attempt(args, plan, item, receipt.parent)
    if json.loads(receipt.read_text()) != actual:
        raise ValueError(f"accepted run changed: {receipt}")
    return run


def execute_one(args, plan, item, cell):
    parent = args.output_dir / item["output_subdirectory"]
    path = parent / f"attempt-{len(list(parent.glob('attempt-*'))) + 1:03d}"
    path.mkdir(parents=True, exist_ok=False)
    try:
        if implementation_fingerprint()[1] != plan["implementation_sha256"]:
            raise ValueError("source changed during execution")
        preflight(args, plan, path)
        job = make_job(args, item, cell, path / "service")
        result = driver.execute_job(args, job)
        if result["status"] != "COMPLETE":
            raise RuntimeError(f"job failed, inspect {path}/service/job.json")
        run, receipt = load_attempt(args, plan, item, path)
        write(path / "accepted.json", receipt)
        return run
    except (Exception, KeyboardInterrupt) as exc:
        write(path / "failure.json", {"type": type(exc).__name__, "error": str(exc)})
        raise


def run_suite(args, plan, runs):
    cells = {c["cell_id"]: c for c in load_manifest(args.manifest)[0]["cells"]}
    gates = {}
    progress = {
        "status": "RUNNING",
        "accepted_jobs": [],
        "current_job": None,
        "completed_formal_runs": 0,
        "completed_gate_runs": 0,
    }

    def record(item, run):
        gate = item["arm"] == "r1"
        if gate:
            gates[item["cell_id"]] = run
        else:
            runs[key(item)] = run
        progress["completed_gate_runs" if gate else "completed_formal_runs"] += 1
        progress["accepted_jobs"].append(
            {
                "job": item["output_subdirectory"],
                "run_id": run["run_id"],
                "cohort": run["cohort"],
                "path": run["path"],
            }
        )
        progress["current_job"] = None

    directory = args.output_dir
    reporting = False
    try:
        pending = []
        for item in plan["new_jobs"]:
            existing = accepted(args, plan, item)
            if existing is None:
                pending.append(item)
            else:
                record(item, existing)
        if progress["completed_formal_runs"] and set(gates) != set(CELLS):
            raise ValueError("missing accepted r=1 evidence for existing measurements")
        if args.preflight_only:
            placement(args)
            preflight(args, plan, directory)
        if args.execute and pending:
            placement(args)
            verified = False
            for count, item in enumerate(pending):
                if count == args.max_jobs:
                    break
                if item["arm"] != "r1" and not verified:
                    driver.verify_gate(args, {"selected_cells": CELLS}, runs=list(gates.values()))
                    verified = True
                progress["current_job"] = item["output_subdirectory"]
                write(directory / "progress.json", progress)
                print(
                    f"[{item['job_order']}/{len(plan['new_jobs'])}] {progress['current_job']}",
                    flush=True,
                )
                record(item, execute_one(args, plan, item, cells[item["cell_id"]]))
                write(directory / "progress.json", progress)
        if len(progress["accepted_jobs"]) == len(plan["new_jobs"]):
            progress["status"] = "COMPLETE"
        elif args.execute or args.report_only:
            progress["status"] = "PARTIAL"
        else:
            progress["status"] = "PREFLIGHT_ONLY" if args.preflight_only else "PLAN_ONLY"
        reporting = True
        save_report(directory, plan, runs, progress)
    except (Exception, KeyboardInterrupt) as exc:
        progress.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
        if not reporting and progress["current_job"]:
            # Keep the last valid measurements visible even after a later job fails.
            save_report(directory, plan, runs, progress)
        raise
    finally:
        write(directory / "progress.json", progress)
    return progress["status"]


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    if args.max_jobs is not None and (not args.execute or args.max_jobs < 1):
        parser.error("--max-jobs requires --execute and a positive limit")
    args.history_root = args.history_root.resolve()
    args.manifest = args.history_root / "inputs/manifest.json"
    directory = args.output_dir = args.output_dir.resolve()
    if directory.is_relative_to(args.history_root):
        parser.error("use a new directory outside the read-only historical experiment")
    continuing = args.resume or args.report_only
    if directory.exists() and not continuing:
        parser.error(f"refusing to overwrite {directory}")
    plan, runs = build_plan(args.history_root, args.manifest)
    if not continuing:
        directory.mkdir(parents=True, exist_ok=False)
    with (directory / ".matrix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if continuing:
            frozen = json.loads((directory / "plan.json").read_text())
            if args.report_only:
                plan["implementation_sha256"] = frozen["implementation_sha256"]
            if plan != frozen:
                raise ValueError(
                    "matrix plan or implementation changed, use a new output directory"
                )
        else:
            write(directory / "plan.json", plan)
            write(directory / "experiment-manifest.json", args.manifest.read_bytes())
            csv_file(directory / "new-jobs.csv", plan["new_jobs"])
        status = run_suite(args, plan, runs)
    print(
        f"{status} | {directory} | {plan['planned_formal_runs']} planned measurements, "
        f"{plan['planned_gate_runs']} gates, {len(plan['reused_runs'])} historical runs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
