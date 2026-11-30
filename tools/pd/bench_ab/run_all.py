"""Run only A/B: E0 gate, over-HBM prefix reuse, and Decode/Prefill interference."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import signal
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from common import HERE, OFFICIAL_SHA, csv_values, dump_json, utc_now
from preflight import collect_gate, compare_gate, hardware_preflight
from server_runner import Config, ServerRunner, add_arguments, detect_topology, ensure_sources
from summarize import write_report
from workload_client import LoadConfig, add_load_arguments, load_factory, run_e1, run_e2


async def execute(args):
    config, load = Config.from_args(args), LoadConfig.from_args(args)
    groups, experiments = csv_values(args.groups), csv_values(args.experiments)
    if not groups or len(set(groups)) != len(groups) or set(groups) - {"a", "b"}:
        raise ValueError("--groups must select a,b (no duplicate groups)")
    if (
        not experiments
        or len(set(experiments)) != len(experiments)
        or set(experiments) - {"e0", "e1", "e2"}
    ):
        raise ValueError("--experiments must select e0,e1,e2")
    output = args.output_dir or Path("/tmp") / (
        "minisgl-bench-ab-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
        + uuid4().hex[:8]
    )
    output = output.resolve()
    if output == config.model_path or config.model_path in output.parents:
        raise ValueError("Results must be outside the read-only model mount")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Results: {output}", flush=True)
    manifest = {
        "status": "RUNNING",
        "started_utc": utc_now(),
        "config": asdict(config),
        "workload": asdict(load),
        "hardware_profile": getattr(args, "hardware_profile", None),
        "model_profile": getattr(args, "model_profile", None),
        "profile_stage": getattr(args, "stage", None),
        "groups": groups,
        "experiments": experiments,
        "official_sha": OFFICIAL_SHA,
        "timing_scope": "raw token-ID HTTP/SSE; includes connection, frontend, hash preparation and service admission; excludes offline workload generation",
        "source_note": "A runs the unchanged upstream online Scheduler behind a benchmark-only raw-token frontend; B runs real RoutedPDClient/WorkerService",
    }
    runner = ServerRunner(config, output)
    manifest["geometry"] = runner.geometry
    manifest["benchmark_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))
    }
    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        if config.dry_run:
            if not all((config.gpu_numa_nodes, config.cpu_numa_nodes, config.history_nodes)):
                raise ValueError(
                    "--dry-run requires --gpu-numa-nodes, --cpu-numa-nodes and --history-nodes; it does not probe GPUs"
                )
            runner.topology = {
                "gpu_nodes": config.gpu_numa_nodes,
                "cpu_nodes": config.cpu_numa_nodes,
                "history_nodes": config.history_nodes,
                "frontend_cpus": list(config.frontend_cpus or sorted(os.sched_getaffinity(0))),
                "worker_cpus": config.worker_cpus,
            }
            manifest["plans"] = {}
            for profile in ("e1", "e2"):
                for group in groups:
                    plan, commands = runner.commands(group, profile)
                    manifest["plans"][f"{group}/{profile}"] = {
                        "resources": plan,
                        "commands": [argv for _, argv, _, _ in commands],
                    }
            manifest["status"] = "DRY_RUN"
            return 0
        if "e0" in experiments:
            hardware = await hardware_preflight(config, output / "e0", need_official="a" in groups)
            runner.sources, runner.topology = hardware["source_shas"], hardware["topology"]
        else:
            runner.sources = ensure_sources(config, need_official="a" in groups)
            runner.topology = detect_topology(config)
        manifest["source_shas"], manifest["topology"] = runner.sources, runner.topology
        factory = load_factory(config.model_path, config.seed)
        if "e0" in experiments:
            gate = {}
            for group in groups:
                # Keep the last E0 service alive for the first E1 sweep to save a reload.
                await runner.start(group, "e1" if "e1" in experiments else "e2")
                gate[group] = await collect_gate(
                    runner.url,
                    factory,
                    load,
                    group,
                    output / "e0" / f"tokens_{group}.json",
                    config.timeout,
                )
            if len(gate) == 2:
                result = compare_gate(gate["a"], gate["b"])
            else:
                result = {
                    "status": "PARTIAL",
                    "note": "A single group cannot establish A/B token equality",
                }
            dump_json(output / "e0/consistency.json", result)
            if result["status"] == "FAIL":
                raise RuntimeError("E0 token-ID gate failed; performance sampling was not started")
        for experiment in (e for e in ("e1", "e2") if e in experiments):
            order = list(groups)
            if runner.current and runner.current[1] == experiment and runner.current[0] in order:
                order.remove(runner.current[0])
                order.insert(0, runner.current[0])
            for group in order:
                await runner.start(group, experiment)
                await (run_e1 if experiment == "e1" else run_e2)(
                    runner.url,
                    factory,
                    load,
                    group=group,
                    output=output / group / experiment,
                    timeout=config.timeout,
                )
        manifest["status"] = "COMPLETE"
    except BaseException as exc:
        manifest.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        (output / "error.log").write_text(traceback.format_exc())
        print(f"FAIL: {manifest['error']}", file=sys.stderr, flush=True)
    finally:
        try:
            await runner.stop()
        except BaseException as exc:
            manifest.update(status="FAIL", cleanup_error=f"{type(exc).__name__}: {exc}")
        manifest.update(finished_utc=utc_now(), lifecycle=runner.events)
        dump_json(output / "run.json", manifest)
        try:
            rows = write_report(output)
            if manifest["status"] == "COMPLETE" and any(r["failed"] for r in rows):
                manifest["status"] = "COMPLETE_WITH_FAILURES"
                dump_json(output / "run.json", manifest)
                write_report(output)
        except Exception as exc:
            manifest.update(status="FAIL", report_error=str(exc))
            dump_json(output / "run.json", manifest)
        print(f"{manifest['status']}: {output / 'report.md'}", flush=True)
    return {"COMPLETE": 0, "COMPLETE_WITH_FAILURES": 2, "DRY_RUN": 0}.get(manifest["status"], 1)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    add_load_arguments(parser)
    parser.add_argument("--experiments", default="e0,e1,e2")
    parser.add_argument("--groups", default="a,b")
    parser.add_argument(
        "--output-dir", type=Path, help="Must be a new directory; default unique /tmp path"
    )
    return parser


def main():
    sys.exit(asyncio.run(execute(build_parser().parse_args())))


if __name__ == "__main__":
    main()
