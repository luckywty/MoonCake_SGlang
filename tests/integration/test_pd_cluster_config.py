import os
import random
import signal
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from minisgl.disagg import launcher
from minisgl.disagg.cluster_config import local_plan, remote_addresses
from minisgl.disagg.mooncake_runtime import MooncakeRuntime
from minisgl.disagg.router import RandomRouter, WorkerPool
from minisgl.disagg.transfer import TransferBackendUnavailable


def arguments(*extra):
    args, rest = launcher.parser().parse_known_args(["--model", "/models/tiny", *extra])
    assert not rest
    return args


def test_launcher_close_tolerates_residual_history_file(tmp_path, caplog):
    root = tmp_path / "history"
    root.mkdir()
    path = root / "manifest.json"
    path.write_text("{}")
    residual = root / "leftover.tmp"
    residual.write_text("retain unexpected files")
    args = arguments()
    args.shared_history_manifest_path = str(path)
    supervisor = launcher.ClusterSupervisor(args, [], [], [], [])
    try:
        supervisor.close()
        assert not path.exists()
        assert residual.read_text() == "retain unexpected files"
        assert "history" in caplog.text and "cleanup" in caplog.text
        supervisor.close()  # Repeated cleanup is harmless even with a retained directory.
    finally:
        launcher.atexit.unregister(supervisor.close)


def test_launcher_pool_error_does_not_skip_other_resources_or_manifests(tmp_path):
    args = arguments()
    args.shm_manifest_path = str(tmp_path / "relay.json")
    root = tmp_path / "history"
    root.mkdir()
    args.shared_history_manifest_path = str(root / "manifest.json")
    for path in (args.shm_manifest_path, args.shared_history_manifest_path):
        Path(path).write_text("{}")
    supervisor = launcher.ClusterSupervisor(args, [], [], [], [])
    failure = RuntimeError("injected relay cleanup failure")
    supervisor.relay = Mock(close=Mock(side_effect=failure))
    server, history_pool = Mock(), Mock()
    supervisor.history_server, supervisor.history_pool = server, history_pool
    try:
        with pytest.raises(RuntimeError) as error:
            supervisor.close()
        assert error.value is failure
        server.close.assert_called_once()
        history_pool.close.assert_called_once()
        assert not root.exists()
        assert not Path(args.shm_manifest_path).exists()
        assert supervisor.history_server is supervisor.history_pool is None
        supervisor.relay.close.side_effect = None
        supervisor.close()
        server.close.assert_called_once()
        history_pool.close.assert_called_once()
    finally:
        launcher.atexit.unregister(supervisor.close)


def test_launcher_keeps_history_mapping_if_its_directory_has_not_closed():
    supervisor = launcher.ClusterSupervisor(arguments(), [], [], [], [])
    error = RuntimeError("injected directory shutdown failure")
    server = Mock(close=Mock(side_effect=error))
    pool = Mock()
    supervisor.history_server, supervisor.history_pool = server, pool
    try:
        with pytest.raises(RuntimeError) as result:
            supervisor.close()
        assert result.value is error
        pool.close.assert_not_called()
        assert supervisor.history_pool is pool
        server.close.side_effect = None
        supervisor.close()
        pool.close.assert_called_once()
    finally:
        launcher.atexit.unregister(supervisor.close)


def test_local_gpu_identity_and_all_ports_are_isolated():
    args = arguments(
        "--num-prefill-workers", "2", "--num-decode-workers", "2", "--prefill-gpus", "3,1"
    )
    plan = local_plan(args, ["0", "1", "2", "3"])
    assert [s.worker_id for s in plan] == ["p-0", "p-1", "d-0", "d-1"]
    assert [s.gpu for s in plan] == ["3", "1", "0", "2"]
    ports = [
        p for s in plan for p in (s.control_port, s.control_port + 1, s.mooncake_port, s.data_port)
    ]
    assert len(set(ports)) == 16 and args.port not in ports
    commands = [launcher.worker_command(s, args, []) for s in plan]
    assert [env["CUDA_VISIBLE_DEVICES"] for _, env in commands] == [s.gpu for s in plan]


def test_host_cache_uses_separate_fixed_native_ports():
    args = arguments("--pd-transfer-backend", "mooncake", "--base-dram-port", "25000")
    args.dram_remote_enabled = True
    specs = local_plan(args, ["0", "1"])
    occupied = set()
    for spec in specs:
        ports = {
            spec.control_port,
            spec.control_port + 1,
            spec.mooncake_port,
            spec.data_port,
            spec.dram_port,
        }
        assert len(ports) == 5 and not occupied.intersection(ports)
        occupied.update(ports)
        command, env = launcher.worker_command(spec, args, ["--pd-dram-remote-pull"])
        assert command[command.index("--pd-dram-port") + 1] == str(spec.dram_port)
        assert env["MC_MIN_RPC_PORT"] == str(spec.mooncake_port)
    args.base_dram_port = specs[0].control_port
    with pytest.raises(ValueError, match="overlaps"):
        local_plan(args, ["0", "1"])


@pytest.mark.parametrize(
    "flags,visible",
    [
        (["--num-prefill-workers", "0"], ["0", "1"]),
        (["--num-decode-workers", "-1"], ["0", "1"]),
        (["--num-prefill-workers", "2"], ["0", "1"]),
        (["--prefill-gpus", "0", "--decode-gpus", "0"], ["0", "1"]),
        (["--prefill-gpus", "9"], ["0", "1"]),
        (["--prefill-gpus", "0,1"], ["0", "1", "2"]),
        (["--base-mooncake-port", "1919"], ["0", "1"]),
        (["--pd-transfer-backend", "mooncake", "--base-mooncake-port", "40000"], ["0", "1"]),
        (["--base-control-port", "65534"], ["0", "1"]),
        (["--worker-host", "0.0.0.0"], ["0", "1"]),
        (["--prefill-numa-nodes", "-1"], ["0", "1"]),
        (["--prefill-cpu-numa-nodes", "-1"], ["0", "1"]),
        (["--decode-cpu-numa-nodes", "0,1"], ["0", "1"]),
        (["--prefill-rdma-devices", "mlx5_0,mlx5_1"], ["0", "1"]),
    ],
)
def test_invalid_cluster_resources_fail_before_spawning(flags, visible):
    with pytest.raises(ValueError):
        local_plan(arguments(*flags), visible)


def test_remote_address_counts_validate_without_a_gpu_inventory():
    args = arguments("--prefill-addrs", "p1:1919,p2:1919", "--decode-addrs", "d1:1919")
    assert remote_addresses(args) == (["p1:1919", "p2:1919"], ["d1:1919"])
    args.num_decode_workers = 2
    with pytest.raises(ValueError, match="count"):
        remote_addresses(args)
    args.num_decode_workers = 1
    args.decode_addrs = ["p1:1919"]
    with pytest.raises(ValueError, match="unique"):
        remote_addresses(args)


def test_numa_hca_and_fixed_native_port_are_passed_per_child(monkeypatch):
    args = arguments(
        "--pd-transfer-backend",
        "mooncake",
        "--prefill-numa-nodes",
        "0",
        "--decode-numa-nodes",
        "1",
        "--prefill-rdma-devices",
        "mlx5_0+mlx5_1",
        "--decode-rdma-devices",
        "mlx5_2",
    )
    monkeypatch.setattr(launcher.shutil, "which", lambda name: "/usr/bin/numactl")
    for spec in local_plan(args, ["0", "1"]):
        command, env = launcher.worker_command(spec, args, ["--max-running-requests", "8"])
        assert command[:3] == [
            "/usr/bin/numactl",
            f"--cpunodebind={spec.numa_node}",
            f"--membind={spec.numa_node}",
        ]
        assert env["MC_MIN_RPC_PORT"] == env["MC_MAX_RPC_PORT"] == str(spec.mooncake_port)
        assert command[command.index("--pd-mooncake-port") + 1] == str(spec.mooncake_port)
        assert command[command.index("--pd-mooncake-device") + 1] == spec.rdma_device


@pytest.mark.parametrize("backend", ["tcp", "shm_dram"])
def test_cpu_nodes_are_separate_from_gpu_and_memory_nodes(monkeypatch, backend):
    from minisgl.server.args import parse_args

    args = arguments(
        "--pd-transfer-backend",
        backend,
        "--prefill-cpu-numa-nodes",
        "0",
        "--decode-cpu-numa-nodes",
        "4",
    )
    args.shm_manifest_path = "/tmp/relay-test.json"
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "/usr/bin/numactl")
    specs = local_plan(args, ["0", "1"], topology={"0": 3, "1": 4})
    assert [s.numa_id for s in specs] == [3, 4]
    assert [s.cpu_numa_node for s in specs] == [0, 4]
    for spec in specs:
        command, _ = launcher.worker_command(spec, args, [])
        if backend == "tcp":
            assert command[:3] == [
                "/usr/bin/numactl",
                f"--cpunodebind={spec.cpu_numa_node}",
                f"--membind={spec.numa_id}",
            ]
        parsed, _ = parse_args(
            command[command.index("-m") + 2 :]
            + ["--dtype", "float32", "--model-source", "huggingface"]
        )
        assert parsed.pd_numa_id == spec.numa_id
        assert parsed.pd_cpu_numa_id == spec.cpu_numa_node


@pytest.mark.parametrize("role,node", [("prefill", "-1"), ("unified", "0")])
def test_worker_cpu_node_requires_nonnegative_split_role(role, node):
    from minisgl.server.args import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--model", "/missing", "--worker-role", role, "--pd-cpu-numa-id", node])


def test_split_entry_applies_cpu_override_before_backend_or_engine(monkeypatch):
    from minisgl.disagg import numa, worker

    args = SimpleNamespace(pd_transfer_backend="shm_dram", pd_numa_id=3, pd_cpu_numa_id=0)
    validation = Mock()
    stop = RuntimeError("stop after binding, before CUDA")
    binding = Mock(side_effect=stop)
    backend = Mock(side_effect=AssertionError("binding must happen first"))
    monkeypatch.setattr(worker, "validate_split_config", validation)
    monkeypatch.setattr(numa, "bind_worker", binding)
    monkeypatch.setattr(worker, "create_transfer_backend", backend)
    with pytest.raises(RuntimeError) as error:
        worker.launch_split_worker(args)
    assert error.value is stop
    validation.assert_called_once_with(args)
    binding.assert_called_once_with(3, cpu_node=0)
    backend.assert_not_called()


def test_bad_tp_is_rejected_before_any_child_is_created(monkeypatch):
    monkeypatch.setattr(launcher, "visible_gpus", lambda: ["0", "1", "2", "3"])
    popen = Mock(side_effect=AssertionError("must not spawn"))
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    with pytest.raises(SystemExit) as error:
        launcher.main(["--model", "/missing", "--num-prefill-workers", "1", "--tp-size", "2"])
    assert error.value.code == 2
    popen.assert_not_called()


def test_startup_failure_reaps_children_already_started(monkeypatch):
    args = arguments("--no-gateway")
    specs = local_plan(args, ["0", "1"])
    child = Mock(pid=1234567)
    child.poll.return_value = None
    popen = Mock(side_effect=[child, RuntimeError("injected failed spawn")])
    killed = []
    monkeypatch.setattr(launcher.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    supervisor = launcher.ClusterSupervisor(
        args, specs, [specs[0].endpoint], [specs[1].endpoint], [], popen=popen
    )
    with pytest.raises(RuntimeError, match="failed spawn"):
        supervisor.run()
    assert killed == [(child.pid, signal.SIGTERM)]
    child.wait.assert_called_once()


def test_shutdown_kills_only_owned_process_groups_after_deadline(monkeypatch):
    args = arguments("--no-gateway", "--shutdown-timeout", "0.01")
    child = Mock(pid=1234567)
    child.poll.return_value = None
    child.wait.side_effect = [subprocess.TimeoutExpired("worker", 0.01), 0]
    signals = []
    monkeypatch.setattr(launcher.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    supervisor = launcher.ClusterSupervisor(args, [], [], [], [])
    supervisor.children = [("p-0", child, "prefill")]
    supervisor.close()
    assert signals == [(child.pid, signal.SIGTERM), (child.pid, signal.SIGKILL)]


def test_seeded_router_draws_from_current_healthy_candidates_only():
    pool = WorkerPool(["p0:1", "p1:1"], ["d0:1", "d1:1"])
    try:
        for node in pool.nodes:
            pool.apply_health(
                node,
                {
                    "status": "ready",
                    "role": node.role,
                    "multiplex_version": 1,
                    "handoff_version": 2,
                    "decode_prefix_reuse": True,
                    "layered_transfer": False,
                    "layout": {},
                },
            )
        router, rng = RandomRouter(pool, 57), random.Random(57)
        for _ in range(12):
            assert router.select_prefill() is rng.choice(pool.prefill_pool)
            assert router.select_decode() is rng.choice(pool.decode_pool)
        pool.mark_unhealthy(pool.decode_pool[0], "retired")
        assert all(router.select_decode() is pool.decode_pool[1] for _ in range(8))
    finally:
        pool.close()


@pytest.mark.parametrize("actual", [22501, 22502])
def test_native_rpc_port_range_is_configured_and_verified(monkeypatch, actual):
    from minisgl.disagg import mooncake_runtime as module

    calls = []

    class Engine:
        def initialize(self, *args):
            calls.append((os.environ["MC_MIN_RPC_PORT"], os.environ["MC_MAX_RPC_PORT"]))
            return 0

        def get_rpc_port(self):
            return actual

        def register_memory(self, *args):
            return 0

        def unregister_memory(self, *args):
            return 0

        def submit_scatter_write(self, *args):
            pass

    native = ModuleType("fake_multi_pd_engine")
    native.SUPPORT_CUDA = True
    native.TransferEngine = Engine
    native.ScatterTransferCompletionStatus = SimpleNamespace(
        COMPLETED=1, FAILED_DRAINED=2, COMPLETION_UNKNOWN=3
    )
    monkeypatch.setitem(sys.modules, native.__name__, native)
    monkeypatch.setattr(
        module, "CudaTransfer", lambda device: SimpleNamespace(activate=nullcontext, info={})
    )
    monkeypatch.setattr(
        MooncakeRuntime, "_configure_rdma", staticmethod(lambda device: ["fake_hca"])
    )
    monkeypatch.setenv("MC_MIN_RPC_PORT", "15000")
    monkeypatch.setenv("MC_MAX_RPC_PORT", "17000")
    runtime = MooncakeRuntime("127.0.0.1", rpc_port=22501, engine_module=native.__name__)
    try:
        if actual == 22501:
            runtime.bind_device(torch.device("cuda:0"))
            assert runtime.session == "127.0.0.1:22501"
        else:
            with pytest.raises(TransferBackendUnavailable, match="ignored"):
                runtime.bind_device(torch.device("cuda:0"))
        assert calls == [("22501", "22501")]
    finally:
        runtime.close()
