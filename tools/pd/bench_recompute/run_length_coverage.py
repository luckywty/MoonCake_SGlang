#!/usr/bin/env python3
"""Plan (default) or explicitly execute fresh-server length/coverage experiments.

Each job owns its process groups, logs, new Workers and pool. This tool never
copies weights, changes repositories, pushes commits or starts P6 work.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import os
import resource
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.pd.bench_ab.common import OFFICIAL_SHA, get_json, model_geometry, token_digest  # noqa: E402
from tools.pd.bench_recompute.length_coverage import (  # noqa: E402
    RESOURCES,
    cell_file,
    encoded,
    implementation_fingerprint,
    load_cell,
    load_manifest,
)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--official-repo", type=Path, default=Path("/tmp/minisgl-official-9a91cfaf"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--phase", choices=("pilot", "r1_gate", "measure", "mechanism", "diagnostic"), required=True)
    p.add_argument("--cells", nargs="+", help="Explicit subset, recorded in the plan")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--gate-root", type=Path, help="Raw r1 artifacts, required before measure/mechanism execution")
    p.add_argument("--execute", action="store_true", help="Actually start GPU services; absent only writes plan")
    add_runtime_arguments(p)
    return p


def add_runtime_arguments(p):
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--prefill-cpus", default="33-38")
    p.add_argument("--decode-cpus", default="49-54")
    p.add_argument("--frontend-cpus", default="31,39")
    p.add_argument("--prefill-cpu-numa-node", type=int, default=4)
    p.add_argument("--decode-cpu-numa-node", type=int, default=6)
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--base-control-port", type=int, default=30001)
    p.add_argument("--official-port", type=int, default=20000)
    p.add_argument("--startup-timeout", type=float, default=600)
    p.add_argument("--request-timeout", type=float, default=300)
    p.add_argument("--shutdown-timeout", type=float, default=45)


def cpus(value):
    result = set()
    for item in value.split(","):
        pair = item.split("-")
        if len(pair) == 1:
            result.add(int(pair[0]))
        elif len(pair) == 2 and 0 <= int(pair[0]) <= int(pair[1]):
            result.update(range(int(pair[0]), int(pair[1]) + 1))
        else:
            raise ValueError("invalid CPU mask")
    if not result or min(result) < 0:
        raise ValueError("empty/negative CPU mask")
    return result


def commands(args, cell, *, group, strategy, repeat, directory):
    py, here = sys.executable, REPO / "tools/pd/bench_recompute"
    front = ["taskset", "-c", args.frontend_cpus]
    url = f"http://127.0.0.1:{args.port}"
    mode = args.phase if args.phase in ("r1_gate", "diagnostic") else "measure"
    client = [*front, py, str(here / "run_system.py"), "--group", group, "--url", url,
        "--workload", str(cell_file(args.manifest, cell["formal"])), "--output-dir", str(directory / "run"),
        "--experiment-manifest", str(args.manifest.resolve()), "--cell-id", cell["cell_id"],
        "--experiment-phase", args.phase, "--mode", mode, "--b-strategy", strategy,
        "--ratio", "0.15", "--check-layer", "1", "--repeat", str(repeat),
        "--load-kind", "closed_loop", "--concurrency", "1", "--output-tokens", "64",
        "--warmup", "0", "--timeout", str(args.request_timeout), "--seed", str(load_manifest(args.manifest)[0]["seed"])]
    if args.phase == "pilot":
        client += ["--requests", "8"]
    if group == "a":
        server = [py, str(REPO / "tools/pd/bench_ab/server_runner.py"), "--group", "a",
            "--profile", "e1", "--e1-hbm-gib", "2.25", "--smoke",
            "--model-path", str(args.model_path.resolve()), "--official-repo", str(args.official_repo.resolve()),
            "--gpus", args.gpus, "--cpu-numa-nodes", f"{args.prefill_cpu_numa_node},{args.decode_cpu_numa_node}",
            "--worker-cpus", args.prefill_cpus, args.decode_cpus, "--frontend-cpus", args.frontend_cpus,
            "--max-seq-len", "9216", "--max-prefill-length", "8192", "--max-running-requests", "16",
            "--port", str(args.port), "--official-port", str(args.official_port), "--idle-memory-mib", "4",
            "--output-dir", str(directory / "server"), "--startup-timeout", str(args.startup_timeout)]
        return {"workers": server, "frontend": None, "client": client}
    client.append("--enable-recompute")
    g0, g1 = args.gpus.split(",")
    worker_mask = ",".join(map(str, sorted(cpus(args.prefill_cpus) | cpus(args.decode_cpus))))
    server = ["taskset", "-c", worker_mask, py, "-m", "minisgl.disagg.launcher",
        "--model", str(args.model_path.resolve()), "--num-prefill-workers", "1", "--num-decode-workers", "1",
        "--prefill-gpus", g0, "--decode-gpus", g1, "--prefill-cpu-numa-nodes", str(args.prefill_cpu_numa_node),
        "--decode-cpu-numa-nodes", str(args.decode_cpu_numa_node), "--base-control-port", str(args.base_control_port),
        "--base-mooncake-port", "30101", "--pd-transfer-backend", "shared_pool_handoff",
        "--pd-dram-cache-mode", "shared_shm", "--pd-dram-cache-bytes", str(RESOURCES["dram_bytes"]),
        "--pd-max-registered-bytes", str(RESOURCES["dram_bytes"]), "--pd-handoff-pin-fraction", "0.5",
        "--pd-enable-selective-recompute", "--pd-recompute-workspace-mib", "512",
        "--pd-recompute-max-batch-size", "4", "--pd-recompute-batch-tokens", "8192", "--pd-batch-wait-ms", "2",
        "--dtype", "bfloat16", "--page-size", "16", "--attention-backend", "fi",
        "--max-seq-len-override", "9216", "--max-extend-length", "8192", "--max-running-requests", "16",
        "--num-pages", "1024", "--disaggregation-decode-enable-radix-cache", "--no-gateway"]
    if args.phase == "diagnostic":
        server.append("--pd-recompute-profile")
    frontend = [*front, py, str(here / "system_server.py"), "--prefill", f"127.0.0.1:{args.base_control_port}",
        "--decode", f"127.0.0.1:{args.base_control_port + 2}", "--port", str(args.port),
        "--max-seq-len", "9216", "--max-inflight-requests", "32", "--stream-workers", "64",
        "--timeout", str(args.request_timeout)]
    return {"workers": server, "frontend": frontend, "client": client}


def validate_runtime_options(args):
    gpu_ids = args.gpus.split(",")
    if (args.repeats < 1 or len(gpu_ids) != 2 or len(set(gpu_ids)) != 2
            or any(not i.isdigit() for i in gpu_ids)):
        raise ValueError("positive repeats and exactly two distinct GPU indices required")
    for value in (args.startup_timeout, args.request_timeout, args.shutdown_timeout):
        if not 0 < value < float("inf"):
            raise ValueError("finite positive timeouts required")
    if any(not 0 < p < 65536 for p in (args.port, args.base_control_port,
                                      args.base_control_port + 2, args.official_port + 10)):
        raise ValueError("invalid service ports")
    masks = [cpus(v) for v in (args.prefill_cpus, args.decode_cpus, args.frontend_cpus)]
    if any(masks[i] & masks[j] for i in range(3) for j in range(i)):
        raise ValueError("worker/frontend CPU masks must be disjoint")


def build_plan(args):
    manifest, sha = load_manifest(args.manifest)
    validate_runtime_options(args)
    selected = [c for c in manifest["cells"] if not args.cells or c["cell_id"] in args.cells]
    if args.cells and (len(set(args.cells)) != len(args.cells)
                       or set(args.cells) != {c["cell_id"] for c in selected}):
        raise ValueError("unknown or duplicate requested cells")
    if args.phase == "mechanism":
        selected = [c for c in selected if c["input_tokens"] in (1024, 8192) and c["coverage"] in (0, .25, .75)]
    if args.phase == "diagnostic" and not args.cells:
        selected = [c for c in selected if (c["input_tokens"], c["coverage"]) in ((1024, 0), (1024, .75), (8192, .75))]
    if not selected:
        raise ValueError("no cells selected for this phase")
    jobs = []
    repeats = range(args.repeats) if args.phase in ("measure", "mechanism") else [0]
    for cell in selected:
        load_cell(args.manifest, cell["cell_id"])
        if cell["target_count"] != 16 or cell["warmup_count"] != 8:
            raise ValueError("suite requires the designed 16 formal and 8 held-out targets per cell")
        for repeat in repeats:
            groups = ["b"] if args.phase in ("r1_gate", "mechanism", "diagnostic") else (["a", "b"] if repeat % 2 == 0 else ["b", "a"])
            for group in groups:
                strategy = "accurate" if args.phase == "mechanism" else "selective"
                job_id = f"{cell['cell_id']}-{group}-{strategy}-repeat{repeat}"
                directory = args.output_dir.resolve() / job_id
                jobs.append({"job_id": job_id, "cell_id": cell["cell_id"], "group": group,
                    "strategy": strategy, "repeat": repeat, "directory": str(directory),
                    "formal_requests": 8 if args.phase == "pilot" else 16,
                    "commands": commands(args, cell, group=group, strategy=strategy, repeat=repeat, directory=directory)})
    return {"schema_version": 1, "experiment_id": manifest["experiment_id"], "experiment_sha256": sha,
        "phase": args.phase, "mode": "EXECUTE" if args.execute else "PLAN_ONLY", "resources": RESOURCES,
        "selected_cells": [c["cell_id"] for c in selected], "jobs": jobs,
        "formal_requests": sum(j["formal_requests"] for j in jobs) * (2 if args.phase == "r1_gate" else 1),
        "freshness": "new Workers and pool for every job; frontend stops before launcher",
        "quality_gate": "UNASSESSED", "performance_gate": "UNASSESSED"}


def check_ports(ports):
    """Probe reusable listeners, allowing closed connections in TIME_WAIT."""
    with ExitStack() as listeners:
        for port in ports:
            listener = listeners.enter_context(socket.socket())
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind(("127.0.0.1", port))
                listener.listen(1)
            except OSError as exc:
                raise OSError(exc.errno, f"planned service port 127.0.0.1:{port}: {exc}") from exc


def preflight(args):
    """Read current allocation; never infer capacity or topology from an older run."""
    masks = [cpus(v) for v in (args.prefill_cpus, args.decode_cpus, args.frontend_cpus)]
    allowed = os.sched_getaffinity(0)
    if not set.union(*masks) <= allowed:
        raise ValueError("configured CPU masks are outside this process's allowed CPUs")
    for mask, node in zip(masks[:2], (args.prefill_cpu_numa_node, args.decode_cpu_numa_node)):
        if not mask <= cpus(Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()):
            raise ValueError("worker CPU mask differs from declared CPU NUMA node")
    geometry = model_geometry(args.model_path)
    if geometry["bytes_per_token"] != RESOURCES["kv_bytes_per_token"]:
        raise ValueError("model KV geometry differs from the frozen Qwen3-8B BF16 budget")
    official_head = None
    if args.phase in ("pilot", "measure"):
        official_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.official_repo, text=True).strip()
        if official_head != OFFICIAL_SHA or subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], cwd=args.official_repo, text=True).strip():
            raise ValueError("official A checkout must already exist, pinned and clean; it is never modified here")
    fields = "index,uuid,name,memory.total,memory.used,pci.bus_id,pstate,power.draw,power.limit,clocks.current.sm,clocks.current.memory,driver_version"
    gpu_text = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True)
    all_gpus = [dict(zip(fields.split(","), [x.strip() for x in line.split(",")])) for line in gpu_text.splitlines()]
    selected = [g for i in args.gpus.split(",") for g in all_gpus if g["index"] == i]
    if len(selected) != 2 or len({g["uuid"] for g in selected}) != 2:
        raise ValueError("two distinct actual GPU UUIDs required")
    for gpu in selected:
        if float(gpu["memory.used"]) > 4:
            raise ValueError("selected GPU is not idle; no existing process will be stopped")
        bus = gpu["pci.bus_id"].lower()
        bus = bus[-12:]  # nvidia-smi may use an eight-digit PCI domain.
        gpu["gpu_memory_numa_node"] = Path(f"/sys/bus/pci/devices/{bus}/numa_node").read_text().strip()
    meminfo = {line.split(":")[0]: int(line.split()[1]) * 1024
               for line in Path("/proc/meminfo").read_text().splitlines() if line.split()[1].isdigit()}
    shm = os.statvfs("/dev/shm")
    lock = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    state = {"allowed_cpus": sorted(allowed), "cpu_masks": [sorted(m) for m in masks],
        "gpus": selected, "nvidia_smi_topology": subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True),
        "memory_available_bytes": meminfo.get("MemAvailable"), "shm_available_bytes": shm.f_bavail * shm.f_frsize,
        "memlock_soft_hard": list(lock),
        "cuda_registration_gate": "Workers must register every complete shared-pool segment; memlock is diagnostic only",
        "model_geometry": geometry, "official_head": official_head,
        "status": Path("/proc/self/status").read_text(), "versions": {}}
    for name in ("torch", "flashinfer-python", "transformers", "minisgl"):
        try:
            state["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            state["versions"][name] = None
    for name in ("memory.max", "memory.current"):
        path = Path("/sys/fs/cgroup") / name
        state[name] = path.read_text().strip() if path.is_file() else None
    # Preserve evidence even when a preflight check fails.
    (args.output_dir / "preflight.json").write_bytes(encoded(state))
    needed = RESOURCES["dram_bytes"]
    if state["shm_available_bytes"] < needed or (state["memory_available_bytes"] or 0) < needed:
        raise ValueError("current RAM or /dev/shm cannot cover the fixed 32 GiB pool")
    # RLIMIT_MEMLOCK alone does not predict cudaHostRegister success. Workers
    # register the complete pool in SharedRelayPool.register_cuda(), and fail
    # startup if registration fails; there is no unpinned fallback.
    if state["memory.max"] not in (None, "max") and state["memory.current"] is not None:
        if int(state["memory.max"]) - int(state["memory.current"]) < needed:
            raise ValueError("current cgroup remaining memory cannot cover the shared pool")
    ports = (args.port, args.base_control_port, args.base_control_port + 2)
    if args.phase != "matrix":
        ports += (args.official_port, args.official_port + 10)
    check_ports(ports)
    return state


def verify_gate(args, plan, *, runs=None):
    from tools.pd.bench_recompute.report_length_coverage import gate_coverage, read_runs

    if runs is None:
        if args.gate_root is None:
            raise ValueError("formal measure/mechanism requires --gate-root with complete raw r1 evidence")
        runs = read_runs([args.gate_root], args.manifest)
    covered = gate_coverage(runs)
    _, implementation = implementation_fingerprint()
    for cid in plan["selected_cells"]:
        _, _, _, cases, _ = load_cell(args.manifest, cid)
        if any((cid, c.case_id, token_digest(c.input_token_ids), 1, 64, implementation) not in covered for c in cases):
            raise ValueError(f"r=1 evidence does not cover all frozen 16 targets: {cid}")


def group_has_live_process(pgid):
    """Ignore reparented zombies, as the existing A runner's cleanup does."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid and fields[0] != "Z":
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
    return False


def stop_owned(process, timeout):
    """Signal only a process group created by this invocation."""
    for sig, grace in ((signal.SIGINT, timeout), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        try:
            # The leader may have exited while its owned children are still alive.
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            process.wait(timeout=1)
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            process.poll()  # Reap the direct child, including a finished client.
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            if not group_has_live_process(process.pid):
                return
            time.sleep(.05)
    raise RuntimeError(f"owned process group {process.pid} did not drain after SIGKILL")


def wait_ready(check, processes, timeout):
    deadline, last = time.monotonic() + timeout, None
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError("owned service exited before ready; inspect its archived log")
        try:
            result = check()
            if result.get("status") == "ready":
                return result
        except (OSError, ValueError, EOFError, RuntimeError, asyncio.TimeoutError) as exc:
            last = str(exc)
        time.sleep(.5)
    raise TimeoutError(f"service readiness timeout: {last}")


def execute_job(args, job, *, start_process=subprocess.Popen):
    """Injectable process seam for CPU lifecycle tests, never GPU evidence."""
    directory = Path(job["directory"])
    directory.mkdir(parents=True, exist_ok=False)
    owned, logs = [], []
    env = dict(os.environ, PYTHONPATH=str(REPO / "python"), TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
               PYTHONDONTWRITEBYTECODE="1")
    result = {"job_id": job["job_id"], "status": "ERROR", "commands": job["commands"]}

    def launch(kind):
        log = (directory / f"{kind}.log").open("xb")
        logs.append(log)
        process = start_process(job["commands"][kind], cwd=REPO, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        owned.append(process)
        return process

    try:
        launch("workers")
        if job["group"] == "b":
            from tools.pd.bench_recompute.system_server import rpc

            for port in (args.base_control_port, args.base_control_port + 2):
                wait_ready(lambda: rpc(f"127.0.0.1:{port}", {"op": "health"}, 2), owned, args.startup_timeout)
            launch("frontend")
        health = wait_ready(lambda: asyncio.run(get_json(f"http://127.0.0.1:{args.port}/health", timeout=2)),
                            owned, args.startup_timeout)
        result["ready_health"] = health
        client = launch("client")
        # A large conservative bound; the client retains strict per-request deadlines.
        limit = args.request_timeout * (2 * job["formal_requests"] + 12)
        client.wait(timeout=limit)
        result.update(client_exit_code=client.returncode, status="COMPLETE" if client.returncode == 0 else "ERROR")
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
    finally:
        # Cancel/drain client, then frontend, then Workers/launcher.
        cleanup_errors = []
        for process in reversed(owned):
            try:
                stop_owned(process, args.shutdown_timeout)
            except Exception as exc:
                cleanup_errors.append(str(exc))
        for log in logs:
            log.close()
        if cleanup_errors:
            result.update(status="ERROR", cleanup_errors=cleanup_errors)
        (directory / "job.json").write_bytes(encoded(result))
    if cleanup_errors:
        raise RuntimeError("owned service cleanup failed; remaining jobs were not started")
    return result


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite {args.output_dir}")
    plan = build_plan(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "plan.json").write_bytes(encoded(plan))
    (args.output_dir / "experiment-manifest.json").write_bytes(args.manifest.read_bytes())
    if not args.execute:
        print(f"PLAN_ONLY: {len(plan['jobs'])} fresh-server jobs, {plan['formal_requests']} formal requests; {args.output_dir / 'plan.json'}")
        return 0
    results = {"status": "RUNNING", "phase": args.phase, "jobs": [], "quality_gate": "UNASSESSED",
               "performance_gate": "UNASSESSED", "not_run_jobs": [j["job_id"] for j in plan["jobs"]]}
    try:
        if args.phase in ("measure", "mechanism"):
            verify_gate(args, plan)
        preflight(args)
        for job in plan["jobs"]:
            result = execute_job(args, job)
            results["jobs"].append(result)
            results["not_run_jobs"].remove(job["job_id"])
            (args.output_dir / "suite-report.json").write_bytes(encoded(results))
        results["status"] = "COMPLETE" if all(r["status"] == "COMPLETE" for r in results["jobs"]) else "REQUEST_FAILURES"
    except (KeyboardInterrupt, Exception) as exc:
        results.update(status="CANCELLED" if isinstance(exc, KeyboardInterrupt) else "ERROR",
                       error_type=type(exc).__name__, error=str(exc))
    finally:
        (args.output_dir / "suite-report.json").write_bytes(encoded(results))
    print(f"{results['status']}: {args.output_dir / 'suite-report.json'}")
    return 0 if results["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
