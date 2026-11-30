"""Own A/B child processes, validate pinned sources, and clean only proven-unused SHM."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from common import (
    GIB,
    HERE,
    OFFICIAL_SHA,
    PROJECT,
    PROTOCOL,
    csv_values,
    dump_json,
    get_json,
    model_geometry,
)


def command(argv, *, cwd=None, timeout=30):
    return subprocess.check_output(
        [str(v) for v in argv], cwd=cwd, text=True, stderr=subprocess.STDOUT, timeout=timeout
    ).strip()


def cpu_list(text):
    result = set()
    for part in text.strip().split(","):
        if part:
            ends = [int(v) for v in part.split("-")]
            result.update(range(ends[0], ends[-1] + 1))
    return result


@dataclass
class Config:
    model_path: Path
    official_repo: Path
    project_repo: Path = PROJECT
    python: str = sys.executable
    gpus: tuple = ("0", "1")
    gpu_numa_nodes: tuple | None = None
    cpu_numa_nodes: tuple | None = None
    history_nodes: tuple | None = None
    worker_cpus: tuple | None = None
    frontend_cpus: tuple | None = None
    e1_hbm_gib: float = 5.0
    dram_gib: float = 32.0
    hash_workers: int = 2
    b_transfer_mode: str = "shm_dram"
    pd_handoff_pin_fraction: float = 0.5
    pd_handoff_queue_timeout: float = 120.0
    pd_handoff_backoff_ms: float = 10.0
    pd_handoff_queue_size: int | None = None
    pd_stream_workers: int | None = None
    pd_dram_batch_pages: int = 8
    max_running_requests: int = 64
    max_seq_len: int = 9216
    max_prefill_length: int = 8192
    page_size: int = 16
    port: int = 1940
    base_control_port: int = 1919
    official_port: int = 20000
    proxy_policy: str = "least-inflight"
    seed: int = 20261129
    timeout: float = 300
    startup_timeout: float = 600
    shutdown_timeout: float = 45
    idle_memory_mib: int = 0
    smoke: bool = False
    dry_run: bool = False

    @classmethod
    def from_args(cls, args):
        values = {key: getattr(args, key) for key in cls.__dataclass_fields__}
        for key in ("model_path", "official_repo", "project_repo"):
            values[key] = values[key].resolve()
        for key in ("gpus", "gpu_numa_nodes", "cpu_numa_nodes", "history_nodes"):
            values[key] = (
                tuple(csv_values(values[key], str if key == "gpus" else int))
                if values[key]
                else None
            )
        values["e1_hbm_gib"] = (
            args.e1_hbm_gib if args.e1_hbm_gib is not None else (0.125 if args.smoke else 5.0)
        )
        values["dram_gib"] = (
            args.dram_gib if args.dram_gib is not None else (1.0 if args.smoke else 32.0)
        )
        values["worker_cpus"] = (
            tuple(tuple(sorted(cpu_list(v))) for v in args.worker_cpus)
            if args.worker_cpus
            else None
        )
        values["frontend_cpus"] = (
            tuple(sorted(cpu_list(args.frontend_cpus))) if args.frontend_cpus else None
        )
        config = cls(**values)
        if bool(config.worker_cpus) != bool(config.frontend_cpus):
            raise ValueError("Supply --worker-cpus and --frontend-cpus together")
        if config.worker_cpus:
            masks = [set(v) for v in (*config.worker_cpus, config.frontend_cpus)]
            if (
                len(config.worker_cpus) != 2
                or any(not m or min(m) < 0 for m in masks)
                or any(masks[i] & masks[j] for i in range(3) for j in range(i + 1, 3))
            ):
                raise ValueError("Worker/frontend CPU masks must be nonempty and disjoint")
        if (
            not math.isfinite(config.pd_handoff_pin_fraction)
            or not 0 < config.pd_handoff_pin_fraction <= 1
            or not math.isfinite(config.pd_handoff_queue_timeout)
            or config.pd_handoff_queue_timeout <= 0
            or not math.isfinite(config.pd_handoff_backoff_ms)
            or config.pd_handoff_backoff_ms <= 0
            or any(
                v is not None and v < 1
                for v in (config.pd_handoff_queue_size, config.pd_stream_workers)
            )
        ):
            raise ValueError("Invalid shared-pool handoff queue/pin/executor configuration")
        if len(config.gpus) != 2 or len(set(config.gpus)) != 2:
            raise ValueError("Exactly two distinct physical --gpus are required")
        for nodes in (config.gpu_numa_nodes, config.cpu_numa_nodes):
            if nodes is not None and (len(nodes) != 2 or min(nodes) < 0):
                raise ValueError("GPU/CPU NUMA overrides require two nonnegative nodes")
        budgets = (
            config.e1_hbm_gib,
            config.dram_gib,
            config.timeout,
            config.startup_timeout,
            config.shutdown_timeout,
        )
        if not 2 <= config.hash_workers <= 4 or any(
            not math.isfinite(v) or v <= 0 for v in budgets
        ):
            raise ValueError("Invalid CPU worker count, budget or timeout")
        if config.pd_dram_batch_pages < 1:
            raise ValueError("pd-dram-batch-pages must be positive")
        if config.page_size != 16 or config.max_running_requests < 16:
            raise ValueError(
                "Use page-size=16 and at least 16 request rows for the specified sweep"
            )
        if config.max_seq_len < (520 if config.smoke else 8256) or config.max_prefill_length < 1:
            raise ValueError("Context must hold the longest input plus its strict output budget")
        if config.idle_memory_mib < 0:
            raise ValueError("idle-memory-mib must be nonnegative")
        return config


def add_arguments(parser):
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Existing read-only model mount; weights are never copied",
    )
    parser.add_argument(
        "--official-repo",
        type=Path,
        default=Path("/tmp/minisgl-official-9a91cfaf"),
        help="Pinned clean checkout; create a code-only detached worktree if absent",
    )
    parser.add_argument("--project-repo", type=Path, default=PROJECT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument(
        "--gpu-numa-nodes", help="Optional real NUMA assertions, e.g. 3,4; never spoof topology"
    )
    parser.add_argument(
        "--cpu-numa-nodes", help="CPU binding nodes, e.g. 0,4; default selects permitted CPUs"
    )
    parser.add_argument(
        "--history-nodes", help="Default: all allowed memory nodes; independent of relay nodes"
    )
    parser.add_argument(
        "--worker-cpus",
        nargs=2,
        metavar=("GPU0_CPUS", "GPU1_CPUS"),
        help="Explicit disjoint CPU lists/ranges; requires --frontend-cpus",
    )
    parser.add_argument(
        "--frontend-cpus", help="CPU list/ranges for both groups' frontends and B hash workers"
    )
    parser.add_argument("--e1-hbm-gib", type=float)
    parser.add_argument("--dram-gib", type=float)
    parser.add_argument("--hash-workers", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument(
        "--b-transfer-mode", choices=("shm_dram", "shared_pool_handoff"), default="shm_dram"
    )
    parser.add_argument("--pd-handoff-pin-fraction", type=float, default=0.5)
    parser.add_argument("--pd-handoff-queue-timeout", type=float, default=120.0)
    parser.add_argument("--pd-handoff-backoff-ms", type=float, default=10.0)
    parser.add_argument("--pd-handoff-queue-size", type=int)
    parser.add_argument("--pd-stream-workers", type=int)
    parser.add_argument(
        "--pd-dram-batch-pages",
        type=int,
        default=8,
        help="Pages per internal DRAM copy block; handoff still submits the whole request",
    )
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=9216)
    parser.add_argument("--max-prefill-length", type=int, default=8192)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--port", type=int, default=1940)
    parser.add_argument("--base-control-port", type=int, default=1919)
    parser.add_argument("--official-port", type=int, default=20000)
    parser.add_argument(
        "--proxy-policy", choices=("least-inflight", "round-robin"), default="least-inflight"
    )
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--shutdown-timeout", type=float, default=45)
    parser.add_argument(
        "--idle-memory-mib",
        type=int,
        default=0,
        help="Idle threshold after all selected-GPU compute PIDs exit; 0 requires literal zero",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plans; no model processes, SHM creation or worktree writes",
    )


def ensure_sources(config, *, need_official=True):
    repo = config.project_repo
    if not (repo / "python/minisgl/disagg/launcher.py").is_file():
        raise ValueError("--project-repo is not MoonCake_SGlang")
    if command(["git", "diff", "HEAD", "--", "python"], cwd=repo):
        raise ValueError(
            "Commit/stash inference-source edits before benchmarking; scripts may remain uncommitted"
        )
    result = {"b": command(["git", "rev-parse", "HEAD"], cwd=repo)}
    if need_official:
        if not config.official_repo.exists():
            command(
                ["git", "worktree", "add", "--detach", config.official_repo, OFFICIAL_SHA], cwd=repo
            )
        sha = command(["git", "rev-parse", "HEAD"], cwd=config.official_repo)
        if sha != OFFICIAL_SHA or command(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=config.official_repo
        ):
            raise ValueError("Group A requires a clean checkout at the full pinned official SHA")
        result["a"] = sha
    return result


def gpu_snapshot(gpus):
    rows = command(
        [
            "nvidia-smi",
            "-i",
            ",".join(gpus),
            "--query-gpu=index,uuid,pci.bus_id,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    result = []
    for row in rows.splitlines():
        index, uuid, bus, used, total = (item.strip() for item in row.split(","))
        result.append(
            {
                "index": index,
                "uuid": uuid,
                "pci_bus_id": bus,
                "used_mib": int(used),
                "total_mib": int(total),
            }
        )
    if len(result) != 2:
        raise RuntimeError("nvidia-smi did not return the two requested GPUs")
    apps = command(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]
    )
    uuids = {row["uuid"] for row in result}
    processes = [line for line in apps.splitlines() if line.split(",", 1)[0].strip() in uuids]
    return {"gpus": result, "compute_processes": processes}


async def wait_gpu_idle(config, timeout=None):
    deadline = time.monotonic() + (config.shutdown_timeout if timeout is None else timeout)
    while True:
        state = await asyncio.to_thread(gpu_snapshot, config.gpus)
        if not state["compute_processes"] and all(
            g["used_mib"] <= config.idle_memory_mib for g in state["gpus"]
        ):
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Selected GPUs are not idle; no unrelated processes were killed: {state}"
            )
        await asyncio.sleep(0.5)


def detect_topology(config):
    snapshot = gpu_snapshot(config.gpus)
    by_index = {row["index"]: row for row in snapshot["gpus"]}
    nodes = []
    for gpu in config.gpus:
        row = by_index.get(gpu) or next((r for r in snapshot["gpus"] if r["uuid"] == gpu), None)
        if row is None:
            raise ValueError("Use physical GPU indices or full UUIDs")
        node = int(
            (
                Path("/sys/bus/pci/devices") / row["pci_bus_id"][-12:].lower() / "numa_node"
            ).read_text()
        )
        if node < 0:
            raise ValueError("GPU NUMA identity is unavailable; verify host topology first")
        nodes.append(node)
    if config.gpu_numa_nodes and tuple(nodes) != config.gpu_numa_nodes:
        raise ValueError(f"Real GPU NUMA nodes {nodes} differ from --gpu-numa-nodes")
    allowed = os.sched_getaffinity(0)
    available = {
        int(p.parent.name[4:]): sorted(cpu_list(p.read_text()) & allowed)
        for p in Path("/sys/devices/system/node").glob("node*/cpulist")
    }
    cpu_nodes = list(config.cpu_numa_nodes or ())
    if not cpu_nodes:
        for node in nodes:
            choices = [n for n, cpus in available.items() if cpus]
            cpu_nodes.append(
                node if available.get(node) else min(choices, key=lambda n: (cpu_nodes.count(n), n))
            )
    if any(not available.get(n) for n in cpu_nodes):
        raise ValueError("A selected CPU node has no CPUs inside this cpuset")
    status = Path("/proc/self/status").read_text()
    allowed_mem = cpu_list(re.search(r"^Mems_allowed_list:\s*(.+)$", status, re.M)[1])
    history = list(config.history_nodes or sorted(allowed_mem))
    if not history or not set(history) <= allowed_mem or not set(nodes) <= set(history):
        raise ValueError("History nodes must be allowed and contain both GPU memory nodes")
    per_worker = [available[n] for n in cpu_nodes]
    if config.worker_cpus:
        per_worker = [list(cpus) for cpus in config.worker_cpus]
        if any(
            not set(cpus) <= set(available[n])
            for cpus, n in zip(per_worker, cpu_nodes, strict=True)
        ):
            raise ValueError("Worker CPU mask must belong to its selected CPU NUMA node and cpuset")
        if not set(config.frontend_cpus) <= allowed:
            raise ValueError("Frontend CPU mask is outside this cpuset")
    worker_cpus = set().union(*per_worker)
    return {
        "gpu_nodes": nodes,
        "cpu_nodes": cpu_nodes,
        "history_nodes": history,
        "worker_cpus": per_worker,
        "frontend_cpus": list(config.frontend_cpus)
        if config.frontend_cpus
        else sorted(allowed - worker_cpus or allowed),
        "allowed_cpus": sorted(allowed),
        "gpus": snapshot["gpus"],
    }


def resource_plan(config, geometry, topology, profile):
    # Use the actual production planning code, without loading weights/CUDA or creating SHM.
    sys.path.insert(0, str(config.project_repo / "python"))
    from minisgl.disagg.cluster_config import shm_staging_plan
    from minisgl.disagg.dram_protocol import DramConfig
    from minisgl.disagg.shared_dram_pool import build_shared_manifest
    from minisgl.disagg.shm_relay_pool import build_manifest

    page_bytes = geometry["bytes_per_token"] * config.page_size
    pages = int(config.e1_hbm_gib * GIB) // page_bytes if profile == "e1" else None
    context = min(config.max_seq_len, pages * config.page_size) if pages else config.max_seq_len
    max_prompt = (
        (256 if profile == "e1" else 512) if config.smoke else (4608 if profile == "e1" else 8192)
    )
    if context < max_prompt + (8 if config.smoke else (128 if profile == "e1" else 64)):
        raise ValueError("HBM/context budget cannot fit one longest request")
    model = SimpleNamespace(
        num_layers=geometry["layers"],
        num_kv_heads=geometry["kv_heads"],
        head_dim=geometry["head_dim"],
    )
    nodes = sorted(set(topology["gpu_nodes"]))
    attrs = SimpleNamespace(
        pd_max_transfer_bytes=max_prompt * geometry["bytes_per_token"],
        pd_max_registered_bytes=int(config.dram_gib * GIB) + 2 * GIB,
        model_config=model,
        dtype=SimpleNamespace(itemsize=2),
        max_seq_len=context,
        pd_layers_per_chunk=1,
        pd_staging_slots=3,
        pd_shm_overflow_slots=int(len(nodes) == 2),
        max_running_req=config.max_running_requests,
    )
    plan = shm_staging_plan(attrs)
    relay = build_manifest(
        "minisgl_bench_plan",
        [("p-0", topology["gpu_nodes"][0])],
        plan,
        bytes_per_token=geometry["bytes_per_token"],
        layers=geometry["layers"],
        layers_per_chunk=1,
        local_slots=3,
        overflow_slots=attrs.pd_shm_overflow_slots,
        numa_nodes=nodes,
    )
    history = build_shared_manifest(
        name="minisgl_history_bench_plan",
        page_bytes=page_bytes,
        page_size=config.page_size,
        capacity_bytes=int(config.dram_gib * GIB),
        numa_nodes=topology["history_nodes"],
        worker_numa={"p-0": topology["gpu_nodes"][0], "d-0": topology["gpu_nodes"][1]},
        directory_socket="/tmp/bench-ab-plan.sock",
        secret="0" * 32,
    )
    relay_bytes = relay.registered_bytes if config.b_transfer_mode == "shm_dram" else 0
    dram = DramConfig(
        capacity_bytes=int(config.dram_gib * GIB), batch_pages=config.pd_dram_batch_pages
    )
    return {
        "profile": profile,
        "num_pages": pages,
        "hbm_kv_bytes_per_gpu": pages * page_bytes if pages else None,
        "max_seq_len": context,
        "max_transfer_bytes": attrs.pd_max_transfer_bytes,
        "history_budget_bytes": int(config.dram_gib * GIB),
        "history_registered_bytes": history.registered_bytes,
        "history_pages": history.capacity,
        "relay_registered_bytes": relay_bytes,
        "required_shm_bytes": history.registered_bytes + relay_bytes,
        "max_registered_bytes": history.registered_bytes + relay_bytes + 65536,
        "b_transfer_mode": config.b_transfer_mode,
        "relay_nodes": nodes,
        "page_bytes": page_bytes,
        "dram_batch_pages": dram.batch_pages,
        "dram_staging_bytes_per_gpu": dram.gpu_staging_bytes(page_bytes),
    }


def clean_stale_shm(directory=Path("/dev/shm"), proc=Path("/proc")):
    """No wildcard unlink: inspect owner, mappings AND open fds before each cleanup sweep."""
    candidates = [
        p
        for p in directory.iterdir()
        if re.fullmatch(r"minisgl_[A-Za-z0-9_]+_numa_\d+", p.name)
        and p.stat().st_uid == os.getuid()
    ]
    if not candidates:
        return []
    references = set()
    for process in proc.glob("[0-9]*"):
        try:
            if process.stat().st_uid != os.getuid():
                continue
            maps = (process / "maps").read_text()
            for path in candidates:
                if str(path) in maps:
                    references.add(path)
            for fd in (process / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                except FileNotFoundError:
                    continue
                references.update(p for p in candidates if target == str(p))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as exc:
            raise RuntimeError("Cannot prove SHM is unused; refusing cleanup") from exc
    if references:
        raise RuntimeError(
            f"Existing processes still own SHM segments: {sorted(map(str, references))}"
        )
    for path in candidates:
        path.unlink()
    return [p.name for p in candidates]


def process_table():
    result = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            result[int(path.parent.name)] = {
                "state": fields[0],
                "ppid": int(fields[1]),
                "start": fields[19],
            }
        except (OSError, IndexError, ValueError):
            continue
    return result


def benchmark_ports(config, group):
    ports = [config.port]
    if group == "a":
        ports += [config.official_port + i * 10 + offset for i in range(2) for offset in (0, 1)]
    else:
        # local_plan: control/distributed = base+0..3; data = base_mooncake+1,+3.
        ports += list(range(config.base_control_port, config.base_control_port + 4)) + [
            19501,
            19503,
        ]
    if len(set(ports)) != len(ports) or any(not 0 < p < 65536 for p in ports):
        raise ValueError(f"Overlapping or invalid benchmark ports: {ports}")
    return ports


def port_diagnostics(port, *, proc_root=Path("/proc")):
    """Read TCP states and visible owners without requiring ss/netstat."""
    records, errors = [], []
    names = {"01": "ESTABLISHED", "06": "TIME_WAIT", "08": "CLOSE_WAIT", "0A": "LISTEN"}
    for family in ("tcp", "tcp6"):
        try:
            for line in (proc_root / "net" / family).read_text().splitlines()[1:]:
                fields = line.split()
                if len(fields) >= 10 and int(fields[1].rsplit(":", 1)[1], 16) == port:
                    records.append(
                        {
                            "family": family,
                            "local_hex": fields[1],
                            "state": names.get(fields[3], fields[3]),
                            "inode": fields[9],
                            "pids": [],
                        }
                    )
        except (OSError, ValueError, IndexError) as exc:
            errors.append(f"{family}: {exc}")
    owners = {r["inode"]: set() for r in records if r["inode"] != "0"}
    if owners:
        try:
            tasks = list(proc_root.iterdir())
        except OSError as exc:
            errors.append(f"owners: {exc}")
            tasks = []
        for task in tasks:
            if not task.name.isdecimal():
                continue
            try:
                for fd in (task / "fd").iterdir():
                    try:
                        target = str(fd.readlink())
                    except OSError:
                        continue
                    if target.startswith("socket:[") and target.endswith("]"):
                        inode = target[8:-1]
                        if inode in owners:
                            owners[inode].add(int(task.name))
            except OSError:
                continue  # Exited processes and invisible fd tables have no provable owner.
    for record in records:
        record["pids"] = sorted(owners.get(record["inode"], ()))
    return {"sockets": records, "errors": errors}


def check_ports(config, group):
    listeners = []
    try:
        for port in benchmark_ports(config, group):
            listener = socket.socket()
            listeners.append(listener)
            # Match the reusable HTTP listeners: closed connections in TIME_WAIT
            # must not block a group switch. Do not enable SO_REUSEPORT.
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind(("127.0.0.1", port))
                listener.listen(1)  # Still reject live listeners, including wildcard binds.
            except OSError as exc:
                raise OSError(
                    exc.errno,
                    f"Group {group.upper()} port check failed at 127.0.0.1:{port}: "
                    f"{exc.strerror}; TCP snapshot: {port_diagnostics(port)}",
                ) from exc
    finally:
        for listener in listeners:
            listener.close()


class ServerRunner:
    def __init__(self, config, output, *, geometry=None, topology=None):
        self.config, self.output = config, Path(output)
        self.geometry = geometry or model_geometry(config.model_path)
        self.topology = topology
        self.sources, self.children, self.descendants = {}, [], {}
        self.current, self.events = None, []

    @property
    def url(self):
        return f"http://127.0.0.1:{self.config.port}"

    def env(self, repo, gpus):
        env = dict(
            os.environ,
            PYTHONPATH=str(repo / "python"),
            CUDA_VISIBLE_DEVICES=",".join(gpus),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        env["PATH"] = (
            str(Path(self.config.python).absolute().parent)
            + os.pathsep
            + "/usr/local/cuda/bin:"
            + env.get("PATH", "")
        )
        for name in ("MINISGL_GPU_NUMA_MAP", "MINISGL_DISABLE_OVERLAP_SCHEDULING"):
            env.pop(name, None)
        return env

    def commands(self, group, profile):
        c, topo = self.config, self.topology
        plan = resource_plan(c, self.geometry, topo, profile)
        bridge = [
            c.python,
            str(HERE / "token_server.py"),
            "--model-path",
            str(c.model_path),
            "--vocab-size",
            str(self.geometry["vocab_size"]),
            "--max-seq-len",
            str(plan["max_seq_len"]),
            "--max-running-requests",
            str(c.max_running_requests),
            "--max-prefill-length",
            str(c.max_prefill_length),
            "--page-size",
            str(c.page_size),
            "--timeout",
            str(c.timeout),
            "--startup-timeout",
            str(c.startup_timeout),
        ]
        if group == "a":
            result = []
            for i, gpu in enumerate(c.gpus):
                argv = [
                    "numactl",
                    ("--physcpubind=" + ",".join(map(str, c.worker_cpus[i])))
                    if c.worker_cpus
                    else f"--cpunodebind={topo['cpu_nodes'][i]}",
                    f"--membind={topo['gpu_nodes'][i]}",
                    *bridge,
                    "--kind",
                    "unified",
                    "--repo",
                    str(c.official_repo),
                    "--source-sha",
                    OFFICIAL_SHA,
                    "--port",
                    str(c.official_port + 10 * i),
                ]
                if plan["num_pages"]:
                    argv += ["--num-pages", str(plan["num_pages"])]
                result.append((f"a-unified-{i}", argv, c.official_repo, [gpu]))
            proxy = [
                c.python,
                str(HERE / "dp_proxy.py"),
                "--port",
                str(c.port),
                "--policy",
                c.proxy_policy,
                "--timeout",
                str(c.timeout),
                "--cpus",
                ",".join(map(str, topo["frontend_cpus"])),
                "--backends",
                *(f"http://127.0.0.1:{c.official_port + 10 * i}" for i in range(2)),
            ]
            result.append(("a-proxy", proxy, c.project_repo, []))
        else:
            launcher = [
                c.python,
                "-m",
                "minisgl.disagg.launcher",
                "--model-path",
                str(c.model_path),
                "--dtype",
                "bfloat16",
                "--num-prefill-workers",
                "1",
                "--num-decode-workers",
                "1",
                "--prefill-gpus",
                c.gpus[0],
                "--decode-gpus",
                c.gpus[1],
                "--no-gateway",
                "--base-control-port",
                str(c.base_control_port),
                "--prefill-cpu-numa-nodes",
                str(topo["cpu_nodes"][0]),
                "--decode-cpu-numa-nodes",
                str(topo["cpu_nodes"][1]),
                "--pd-transfer-backend",
                c.b_transfer_mode,
                "--pd-handoff-pin-fraction",
                str(c.pd_handoff_pin_fraction),
                "--pd-shm-numa-nodes",
                ",".join(map(str, plan["relay_nodes"])),
                "--pd-dram-cache-mode",
                "shared_shm",
                "--pd-shared-dram-numa-nodes",
                ",".join(map(str, topo["history_nodes"])),
                "--pd-dram-cache-bytes",
                str(plan["history_budget_bytes"]),
                "--pd-dram-batch-pages",
                str(c.pd_dram_batch_pages),
                "--pd-max-transfer-bytes",
                str(plan["max_transfer_bytes"]),
                "--pd-max-registered-bytes",
                str(plan["max_registered_bytes"]),
                "--pd-layers-per-chunk",
                "1",
                "--pd-staging-slots",
                "3",
                "--disaggregation-decode-enable-radix-cache",
                "--routing-policy",
                "cache_aware",
                "--affinity-mode",
                "balanced",
                "--attention-backend",
                "fi",
                "--page-size",
                str(c.page_size),
                "--cuda-graph-max-bs",
                "0",
                "--max-seq-len-override",
                str(plan["max_seq_len"]),
                "--max-running-requests",
                str(c.max_running_requests),
                "--max-prefill-length",
                str(c.max_prefill_length),
                "--pd-max-queued-requests",
                "256",
                "--pd-max-queued-tokens",
                str(c.max_running_requests * c.max_seq_len * 2),
                "--pd-max-pending-transfers",
                str(c.max_running_requests),
                "--pd-output-queue-size",
                "1024",
                "--timeout",
                str(c.timeout),
                "--shutdown-timeout",
                str(c.shutdown_timeout),
            ]
            if plan["num_pages"]:
                launcher += ["--num-pages", str(plan["num_pages"])]
            if c.worker_cpus:
                # bind_worker intersects its NUMA CPUs with inherited affinity.
                # Restrict the launcher too, so every spawned P/D rank inherits
                # only worker CPUs; the separately launched frontend owns its CPUs.
                mask = sorted(set().union(*map(set, c.worker_cpus)))
                launcher = ["numactl", "--physcpubind=" + ",".join(map(str, mask)), *launcher]
            gateway = [
                *bridge,
                "--kind",
                "pd",
                "--repo",
                str(c.project_repo),
                "--source-sha",
                self.sources.get("b", "DRY_RUN"),
                "--port",
                str(c.port),
                "--prefill",
                f"127.0.0.1:{c.base_control_port}",
                "--decode",
                f"127.0.0.1:{c.base_control_port + 2}",
                "--hash-workers",
                str(c.hash_workers),
                "--seed",
                str(c.seed),
                "--cpus",
                ",".join(map(str, topo["frontend_cpus"])),
            ]
            for name in (
                "pd_handoff_queue_timeout",
                "pd_handoff_backoff_ms",
                "pd_handoff_queue_size",
                "pd_stream_workers",
            ):
                value = getattr(c, name)
                if value is not None:
                    gateway += ["--" + name.replace("_", "-"), str(value)]
            result = [
                ("b-cluster", launcher, c.project_repo, list(c.gpus)),
                ("b-gateway", gateway, c.project_repo, []),
            ]
        return plan, result

    def track_descendants(self):
        table = process_table()
        roots = {p.pid for p, _, _ in self.children if p.poll() is None} | {
            pid
            for pid, start in self.descendants.items()
            if pid in table and table[pid]["start"] == start
        }
        changed = True
        while changed:
            changed = False
            for pid, info in table.items():
                if info["ppid"] in roots and pid not in roots:
                    roots.add(pid)
                    self.descendants[pid] = info["start"]
                    changed = True

    async def start(self, group, profile):
        if self.current == (group, profile):
            return await get_json(self.url + "/health")
        await self.stop()
        self.topology = self.topology or await asyncio.to_thread(detect_topology, self.config)
        idle = await wait_gpu_idle(self.config, timeout=2)
        removed = clean_stale_shm()
        check_ports(self.config, group)
        plan, commands = self.commands(group, profile)
        free = shutil.disk_usage("/dev/shm").free
        if group == "b" and free < plan["required_shm_bytes"] + 64 * 1024**2:
            raise ValueError("/dev/shm free space cannot cover both pools plus 64 MiB headroom")
        event = {
            "group": group,
            "profile": profile,
            "plan": plan,
            "idle_before": idle,
            "removed_stale_shm": removed,
            "commands": [argv for _, argv, _, _ in commands],
        }
        self.events.append(event)
        self.current = (group, profile)
        directory = self.output / f"{group}-{profile}"
        directory.mkdir(parents=True, exist_ok=True)
        try:
            for name, argv, repo, gpus in commands:
                log = (directory / f"{name}.log").open("ab")
                try:
                    process = subprocess.Popen(
                        argv,
                        cwd=repo,
                        env=self.env(repo, gpus),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except BaseException:
                    log.close()
                    raise
                self.children.append((process, log, name))
            deadline = time.monotonic() + self.config.startup_timeout
            last_error = None
            while time.monotonic() < deadline:
                self.track_descendants()
                exited = [
                    (name, p.returncode) for p, _, name in self.children if p.poll() is not None
                ]
                if exited:
                    raise RuntimeError(
                        f"Service exited during startup: {exited}; inspect {directory}"
                    )
                try:
                    health = await get_json(self.url + "/health", timeout=2)
                    if health.get("protocol") == PROTOCOL and health.get("status") == "ready":
                        identities = health.get("backends", [health])
                        expected_sha = OFFICIAL_SHA if group == "a" else self.sources["b"]
                        if any(h.get("source_sha") != expected_sha for h in identities):
                            raise ValueError("HTTP endpoint belongs to a different code revision")
                        if group == "b":
                            workers = health["workers"]
                            if not workers[1].get("decode_radix_cache") or any(
                                w.get("transfer_mode") != self.config.b_transfer_mode
                                for w in workers
                            ):
                                raise ValueError(
                                    "B did not enable the selected transfer mode and D Radix"
                                )
                            actual_pages = [w["num_pages"] for w in workers]
                        else:
                            actual_pages = []
                            for i in range(2):
                                text = (directory / f"a-unified-{i}.log").read_text(
                                    errors="replace"
                                )
                                allocated = re.findall(
                                    r"Allocating (\d+) tokens for KV cache", text
                                )
                                if not allocated:
                                    raise ValueError(
                                        "Missing official Engine KV allocation evidence"
                                    )
                                actual_pages.append(int(allocated[-1]) // self.config.page_size)
                        if (
                            plan["num_pages"] is not None
                            and actual_pages != [plan["num_pages"]] * 2
                        ):
                            raise ValueError(
                                f"Requested and actual E1 KV pages differ: {actual_pages}"
                            )
                        event["actual_num_pages"] = actual_pages
                        event["ready_health"] = health
                        event["gpu_after_start"] = await asyncio.to_thread(
                            gpu_snapshot, self.config.gpus
                        )
                        dump_json(directory / "server.json", event)
                        return health
                except (OSError, RuntimeError, ValueError, asyncio.TimeoutError, EOFError) as exc:
                    last_error = str(exc)
                await asyncio.sleep(0.5)
            raise TimeoutError(f"Service not ready: {last_error}; inspect {directory}")
        except BaseException:
            await self.stop()
            raise

    async def stop(self):
        if not self.children:
            return
        self.track_descendants()
        errors = []
        for process, log, name in reversed(self.children):
            if process.poll() is None:
                process.terminate()  # Let the launcher/adapter drain and join its own children.
                try:
                    await asyncio.to_thread(process.wait, self.config.shutdown_timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
                    await asyncio.to_thread(process.wait, 5)
            log.close()
        # Launcher workers create their own sessions. Track them by PID + birth time,
        # rather than using pkill or assuming the launcher's process group contains them.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            table = process_table()
            alive = [
                pid
                for pid, start in self.descendants.items()
                if pid in table and table[pid]["start"] == start and table[pid]["state"] != "Z"
            ]
            for pid in alive:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            if alive:
                await asyncio.sleep(1)
        table = process_table()
        if any(
            pid in table and table[pid]["start"] == start and table[pid]["state"] != "Z"
            for pid, start in self.descendants.items()
        ):
            errors.append("Owned child processes failed to exit")
        self.children.clear()
        self.descendants.clear()
        try:
            idle = await wait_gpu_idle(self.config)
            removed = clean_stale_shm()
            self.events[-1].update(idle_after=idle, removed_after=removed)
        except (OSError, RuntimeError) as exc:
            errors.append(str(exc))
        self.current = None
        if errors:
            raise RuntimeError("; ".join(errors))


async def main_async(args):
    config = Config.from_args(args)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runner = ServerRunner(config, output)
    if config.dry_run:
        if not config.gpu_numa_nodes or not config.cpu_numa_nodes or not config.history_nodes:
            raise ValueError("CPU-only --dry-run requires explicit GPU/CPU/history NUMA nodes")
        runner.topology = {
            "gpu_nodes": config.gpu_numa_nodes,
            "cpu_nodes": config.cpu_numa_nodes,
            "history_nodes": config.history_nodes,
            "frontend_cpus": list(config.frontend_cpus or sorted(os.sched_getaffinity(0))),
            "worker_cpus": config.worker_cpus,
        }
        plan, commands = runner.commands(args.group, args.profile)
        dump_json(
            output / "plan.json", {"plan": plan, "commands": [cmd for _, cmd, _, _ in commands]}
        )
        return
    runner.sources = ensure_sources(config, need_official=args.group == "a")
    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await runner.start(args.group, args.profile)
        print(f"READY {args.group}/{args.profile}: {runner.url}; Ctrl-C to stop", flush=True)
        await asyncio.Event().wait()
    finally:
        await runner.stop()
        dump_json(output / "lifecycle.json", runner.events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--group", choices=("a", "b"), required=True)
    parser.add_argument("--profile", choices=("e1", "e2"), default="e1")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        asyncio.run(main_async(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass


if __name__ == "__main__":
    main()
