"""E0: topology/budgets, real two-process SHM copy checks, and 20-case greedy gate."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import shutil
import signal
import time
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from common import GIB, dump_json, model_geometry, token_digest
from server_runner import (
    Config,
    ServerRunner,
    add_arguments,
    clean_stale_shm,
    command,
    detect_topology,
    ensure_sources,
    resource_plan,
    wait_gpu_idle,
)
from workload_client import LoadConfig, add_load_arguments, load_factory, measure


async def run_verify(argv, env, log, timeout):
    with Path(log).open("wb") as output:
        process = await asyncio.create_subprocess_exec(
            *map(str, argv),
            env=env,
            stdout=output,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = await asyncio.wait_for(process.wait(), timeout)
        finally:
            if process.returncode != 0:
                # A failed parent may leave spawned CUDA children in its session.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), 10)
                except asyncio.TimeoutError:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()
    if code:
        raise RuntimeError(f"Verify exited {code}; inspect {log}")
    result = []
    for line in Path(log).read_text(errors="replace").splitlines():
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                result.append(value)
        except ValueError:
            pass
    return result


async def hardware_preflight(config, output, *, need_official=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state = {
        "status": "RUNNING",
        "memlock_limits_bytes": resource.getrlimit(resource.RLIMIT_MEMLOCK),
    }
    try:
        state["source_shas"] = ensure_sources(config, need_official=need_official)
        state["dependencies"] = {}
        for package in (
            "torch",
            "transformers",
            "flashinfer-python",
            "sgl-kernel",
            "apache-tvm-ffi",
            "fastapi",
            "uvicorn",
        ):
            try:
                state["dependencies"][package] = version(package)
            except PackageNotFoundError:
                state["dependencies"][package] = "missing"
        probes = {
            "nvidia_topology": ["nvidia-smi", "topo", "-m"],
            "numactl": ["numactl", "-H"],
            "dev_shm": ["df", "-h", "/dev/shm"],
            "ulimit_l": ["bash", "-lc", "ulimit -l"],
        }
        for name, argv in probes.items():
            state[name] = await asyncio.to_thread(command, argv)
            (output / f"{name}.txt").write_text(state[name] + "\n")
        state["idle_before"] = await wait_gpu_idle(config, timeout=2)
        state["removed_stale_shm"] = clean_stale_shm()
        topology = state["topology"] = detect_topology(config)
        geometry = state["geometry"] = model_geometry(config.model_path)
        plans = state["plans"] = {
            p: resource_plan(config, geometry, topology, p) for p in ("e1", "e2")
        }
        required = max(p["required_shm_bytes"] for p in plans.values())
        state["shm_free_bytes"] = shutil.disk_usage("/dev/shm").free
        if state["shm_free_bytes"] < required + 64 * 1024**2:
            raise ValueError(
                f"/dev/shm needs {required} bytes for both pools, plus 64 MiB headroom"
            )
        state["disk_free_bytes"] = shutil.disk_usage(output).free
        if state["disk_free_bytes"] < 512 * 1024**2:
            raise ValueError(
                "Less than 512 MiB available for logs/results; weights are never copied"
            )
        cgroup = Path("/sys/fs/cgroup")
        for name in (
            "cpu.max",
            "cpuset.cpus.effective",
            "cpuset.mems.effective",
            "memory.max",
            "memory.current",
        ):
            path = cgroup / name
            if path.exists():
                state[name] = path.read_text().strip()
        memory_limit = state.get("memory.max", "max")
        if (
            memory_limit != "max"
            and int(memory_limit) < required + 2 * geometry["weight_bytes"] + 4 * GIB
        ):
            raise ValueError(
                "Cgroup memory limit cannot cover SHM + two CPU weight loads + 4 GiB headroom"
            )
        environment = ServerRunner(config, output, geometry=geometry, topology=topology).env(
            config.project_repo, config.gpus
        )
        iterations = "2" if config.smoke else "10"
        common = [
            "--prefill-gpu",
            config.gpus[0],
            "--decode-gpu",
            config.gpus[1],
            "--prefill-cpu-numa-node",
            str(topology["cpu_nodes"][0]),
            "--decode-cpu-numa-node",
            str(topology["cpu_nodes"][1]),
            "--iterations",
            iterations,
            "--timeout",
            "120",
        ]
        for script, nodes, extra in (
            ("verify_shm_dram.py", plans["e1"]["relay_nodes"], []),
            (
                "verify_shared_dram_history.py",
                topology["history_nodes"],
                [
                    "--layers",
                    str(geometry["layers"]),
                    "--kv-heads",
                    str(geometry["kv_heads"]),
                    "--head-dim",
                    str(geometry["head_dim"]),
                    "--page-size",
                    str(config.page_size),
                ],
            ),
        ):
            argv = [
                config.python,
                str(config.project_repo / "tools/pd" / script),
                *common,
                "--numa-nodes",
                ",".join(map(str, nodes)),
                *extra,
            ]
            result = await run_verify(
                argv, environment, output / f"{script}.log", config.startup_timeout
            )
            registration = next(
                (r for r in result if r.get("numa_residency_verified") is True), None
            )
            if registration is None or len(registration.get("registrations", [])) != 2:
                raise ValueError(f"Missing real registration/residency evidence: {script}")
            if any(
                r.get("registered_segments") != len(nodes) for r in registration["registrations"]
            ):
                raise ValueError(f"Not all NUMA segments registered by both GPUs: {script}")
            copied = {
                (r.get("direction"), r.get("slot_numa_id", r.get("page_numa_id")))
                for r in result
                if "direction" in r
            }
            if copied != {(direction, node) for direction in ("d2h", "h2d") for node in nodes}:
                raise ValueError(f"Incomplete per-node D2H/H2D evidence: {script}")
            if script == "verify_shared_dram_history.py" and any(
                r.get("correct") is not True for r in result if "direction" in r
            ):
                raise ValueError("Historical KV roundtrip did not prove correctness")
            state[script] = {"command": argv, "evidence": result, "status": "PASS"}
        state["idle_after"] = await wait_gpu_idle(config)
        state["status"] = "PASS"
        return state
    except BaseException as exc:
        state.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dump_json(output / "hardware.json", state)


async def collect_gate(url, factory, load, group, path, timeout=300):
    origin, records = time.perf_counter(), []
    for job in factory.gate(load):
        result = await measure(
            url,
            job,
            group=group,
            experiment="e0",
            level="greedy",
            phase="gate",
            origin=origin,
            timeout=timeout,
        )
        records.append(
            {
                "case": job.key,
                "prompt_ids": job.ids,
                "prompt_sha256": token_digest(job.ids),
                **result,
            }
        )
        dump_json(path, records)  # Preserve evidence even when a later case fails.
        if not result["ok"]:
            raise RuntimeError(
                f"E0 group {group.upper()} request failed: {job.key}: {result.get('error')}; "
                f"inspect {path}"
            )
    return records


def compare_gate(a, b):
    if len(a) != 20 or len(b) != 20:
        raise ValueError("E0 requires exactly 20 fixed short/long cases per group")
    cases = []
    for left, right in zip(a, b):
        if left["case"] != right["case"] or left["prompt_sha256"] != right["prompt_sha256"]:
            raise ValueError("E0 compared different token-ID inputs")
        x, y = left["token_ids"], right["token_ids"]
        divergence = next(
            (i for i in range(max(len(x), len(y))) if i >= len(x) or i >= len(y) or x[i] != y[i]),
            None,
        )
        same = left["ok"] and right["ok"] and divergence is None
        cases.append(
            {
                "case": left["case"],
                "equal": same,
                "first_divergence_0based": divergence,
                "a_token": x[divergence]
                if divergence is not None and divergence < len(x)
                else None,
                "b_token": y[divergence]
                if divergence is not None and divergence < len(y)
                else None,
            }
        )
    matched = sum(c["equal"] for c in cases)
    return {
        "status": "PASS" if matched == 20 else "FAIL",
        "matched": matched,
        "total": 20,
        "exact_match_rate": matched / 20,
        "cases": cases,
        "scope": "20 greedy token-ID cases; separate SHM preflights validate physical copies",
    }


async def main_async(args):
    if args.consistency_only and not (args.url_a or args.url_b):
        raise ValueError("--consistency-only requires at least one benchmark adapter URL")
    config = Config.from_args(args)
    load = LoadConfig.from_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if not args.consistency_only:
        await hardware_preflight(config, args.output_dir)
    factory = load_factory(config.model_path, config.seed)
    records = {}
    for group, url in (("a", args.url_a), ("b", args.url_b)):
        if url:
            records[group] = await collect_gate(
                url, factory, load, group, args.output_dir / f"tokens_{group}.json", config.timeout
            )
    if len(records) == 2:
        result = compare_gate(records["a"], records["b"])
        dump_json(args.output_dir / "consistency.json", result)
        if result["status"] != "PASS":
            raise RuntimeError("Greedy consistency gate failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    add_load_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--consistency-only", action="store_true")
    parser.add_argument("--url-a")
    parser.add_argument("--url-b")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
