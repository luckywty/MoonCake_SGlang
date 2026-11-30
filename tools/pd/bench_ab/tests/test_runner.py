import argparse
import ast
import asyncio
import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from common import GIB, OFFICIAL_SHA, PROJECT, model_geometry
from server_runner import (
    Config,
    ServerRunner,
    add_arguments,
    clean_stale_shm,
    resource_plan,
    wait_gpu_idle,
)
from token_server import official_arguments


@pytest.fixture
def planned(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "hidden_size": 4096,
                "vocab_size": 151936,
            }
        )
    )
    (model / "model.safetensors").write_bytes(b"mock weights, never loaded")
    config = Config(model, tmp_path / "official")
    topology = {
        "gpu_nodes": [3, 4],
        "cpu_nodes": [0, 4],
        "history_nodes": list(range(8)),
        "frontend_cpus": [40, 41, 42],
    }
    return config, model_geometry(model), topology


def test_actual_production_planner_enforces_five_gib_and_two_distinct_pool_budgets(planned):
    config, geometry, topology = planned
    e1, e2 = [resource_plan(config, geometry, topology, name) for name in ("e1", "e2")]
    assert geometry["bytes_per_token"] == 144 * 1024
    assert e1["num_pages"] == (5 * GIB) // (16 * 144 * 1024)
    assert e1["hbm_kv_bytes_per_gpu"] <= 5 * GIB
    assert e1["num_pages"] * 16 == 36400
    assert e1["history_budget_bytes"] == 32 * GIB
    assert e1["history_registered_bytes"] <= 32 * GIB
    assert e1["required_shm_bytes"] == e1["history_registered_bytes"] + e1["relay_registered_bytes"]
    assert e1["max_registered_bytes"] > e1["required_shm_bytes"]
    assert e1["relay_nodes"] == [3, 4] and e1["history_pages"] >= 24 * 4096 // 16
    assert e2["num_pages"] is None and e2["max_transfer_bytes"] >= 8192 * 144 * 1024


def test_shared_handoff_planner_uses_no_relay_and_passes_real_mode_flags(planned, tmp_path):
    from dataclasses import replace

    config, geometry, topology = planned
    config = replace(config, b_transfer_mode="shared_pool_handoff", pd_handoff_queue_timeout=17)
    runner = ServerRunner(config, tmp_path, geometry=geometry, topology=topology)
    plan, commands = runner.commands("b", "e1")
    assert plan["relay_registered_bytes"] == 0
    assert plan["required_shm_bytes"] == plan["history_registered_bytes"]
    launcher, gateway = [c[1] for c in commands]
    assert launcher[launcher.index("--pd-transfer-backend") + 1] == "shared_pool_handoff"
    assert gateway[gateway.index("--pd-handoff-queue-timeout") + 1] == "17"


def flags_in_source(text):
    return {
        n.value
        for n in ast.walk(ast.parse(text))
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and n.value.startswith("--")
        and " " not in n.value
    }


def test_commands_use_real_official_and_current_cli_flags(planned, tmp_path):
    config, geometry, topology = planned
    runner = ServerRunner(config, tmp_path, geometry=geometry, topology=topology)
    plan, a = runner.commands("a", "e1")
    assert len(a) == 3 and a[-1][0] == "a-proxy"
    assert [c[3] for c in a[:2]] == [["0"], ["1"]]
    assert all(str(config.official_repo) in c[1] for c in a[:2])
    args = SimpleNamespace(
        model_path=str(config.model_path),
        port=20000,
        max_seq_len=9216,
        max_running_requests=64,
        max_prefill_length=8192,
        page_size=16,
        num_pages=plan["num_pages"],
    )
    official = subprocess.check_output(
        ["git", "show", f"{OFFICIAL_SHA}:python/minisgl/server/args.py"], cwd=PROJECT, text=True
    )
    assert {s for s in official_arguments(args) if s.startswith("--")} <= flags_in_source(official)
    assert "--worker-role" not in official_arguments(args)  # Not an upstream CLI option.
    _, b = runner.commands("b", "e2")
    launcher = b[0][1]
    sources = [
        PROJECT / "python/minisgl/disagg/launcher.py",
        PROJECT / "python/minisgl/disagg/routing_policy.py",
        PROJECT / "python/minisgl/server/args.py",
        PROJECT / "python/minisgl/disagg/dram_protocol.py",
    ]
    flags = set().union(*(flags_in_source(p.read_text()) for p in sources))
    dram_ast = ast.parse(sources[-1].read_text())
    dram_flags = next(
        n.value
        for n in dram_ast.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_DRAM_FLAGS" for t in n.targets)
    )
    flags.update("--pd-dram-" + item.elts[0].value for item in dram_flags.elts)
    assert {s for s in launcher if s.startswith("--")} <= flags
    for flag in (
        "--disaggregation-decode-enable-radix-cache",
        "--pd-dram-cache-mode",
        "--pd-shared-dram-numa-nodes",
    ):
        assert flag in launcher
    assert "--num-pages" not in launcher  # E2 retains actual engine defaults.
    gateway = b[1][1]
    assert gateway[gateway.index("--hash-workers") + 1] == "2"
    assert "--no-gateway" in launcher  # Avoid accidentally starting a second stock gateway.


@pytest.mark.parametrize(
    "flag,value",
    [("--e1-hbm-gib", "nan"), ("--dram-gib", "-1"), ("--gpus", "0,0"), ("--max-seq-len", "4096")],
)
def test_invalid_budget_and_context_rejected_before_launch(flag, value, tmp_path):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["--model-path", str(tmp_path), flag, value])
    with pytest.raises(ValueError):
        Config.from_args(args)


def test_stale_shm_cleanup_does_not_touch_live_mapping_open_fd_or_other_files(tmp_path):
    shm, proc = tmp_path / "shm", tmp_path / "proc"
    shm.mkdir()
    proc.mkdir()
    segment = shm / "minisgl_history_deadbeef_numa_7"
    segment.write_bytes(b"data")
    other = shm / "unrelated"
    other.write_bytes(b"keep")
    process = proc / "123"
    process.mkdir()
    (process / "fd").mkdir()
    (process / "maps").write_text(str(segment))
    with pytest.raises(RuntimeError, match="still own"):
        clean_stale_shm(shm, proc)
    (process / "maps").write_text("")
    (process / "fd/9").symlink_to(segment)
    with pytest.raises(RuntimeError, match="still own"):
        clean_stale_shm(shm, proc)
    (process / "fd/9").unlink()
    assert clean_stale_shm(shm, proc) == [segment.name]
    assert not segment.exists() and other.read_bytes() == b"keep"


def test_gpu_idle_requires_no_compute_pids_even_when_memory_is_zero(monkeypatch, planned):
    import server_runner

    config, _, _ = planned
    monkeypatch.setattr(
        server_runner,
        "gpu_snapshot",
        lambda _: {"gpus": [{"used_mib": 0}] * 2, "compute_processes": ["GPU, 123"]},
    )
    with pytest.raises(RuntimeError, match="not idle"):
        asyncio.run(wait_gpu_idle(config, timeout=0))
    monkeypatch.setattr(
        server_runner,
        "gpu_snapshot",
        lambda _: {"gpus": [{"used_mib": 16}] * 2, "compute_processes": []},
    )
    config.idle_memory_mib = 64
    assert asyncio.run(wait_gpu_idle(config, timeout=0))["compute_processes"] == []
    config.idle_memory_mib = 0
    with pytest.raises(RuntimeError, match="not idle"):
        asyncio.run(wait_gpu_idle(config, timeout=0))


def test_child_environment_pins_imports_and_places_venv_bin_on_path(planned, tmp_path):
    config, geometry, topology = planned
    config.python = "/root/.venv/bin/python"
    runner = ServerRunner(config, tmp_path, geometry=geometry, topology=topology)
    env = runner.env(config.official_repo, ["1"])
    assert env["PYTHONPATH"] == str(config.official_repo / "python")
    assert env["PATH"].split(os.pathsep)[0] == "/root/.venv/bin"
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("timeout", [False, True])
def test_group_shutdown_waits_for_owned_process_before_gpu_idle_and_shm_cleanup(
    monkeypatch, planned, tmp_path, timeout
):
    import server_runner

    calls = []

    class Process:
        pid = 65530
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            calls.append("terminate")

        def kill(self):
            calls.append("kill")
            self.returncode = -9

        def wait(self, seconds):
            calls.append("wait")
            if timeout and self.returncode is None:
                raise subprocess.TimeoutExpired("mock owned process", seconds)
            self.returncode = self.returncode or 0
            return self.returncode

    async def idle(*args, **kwargs):
        assert process.returncode is not None
        calls.append("gpu_idle")
        return {"compute_processes": []}

    def clean():
        assert calls[-1] == "gpu_idle"
        calls.append("shm_cleanup")
        return []

    config, geometry, topology = planned
    runner = ServerRunner(config, tmp_path, geometry=geometry, topology=topology)
    process = Process()
    runner.children = [(process, SimpleNamespace(close=lambda: None), "owned")]
    runner.events = [{}]
    runner.current = "a", "e1"
    monkeypatch.setattr(server_runner, "process_table", lambda: {})
    monkeypatch.setattr(server_runner, "wait_gpu_idle", idle)
    monkeypatch.setattr(server_runner, "clean_stale_shm", clean)
    asyncio.run(runner.stop())
    assert calls[-2:] == ["gpu_idle", "shm_cleanup"]
    assert ("kill" in calls) == timeout
    assert runner.current is None and not runner.children


def test_failed_e0_parent_terminates_its_owned_process_group(monkeypatch, tmp_path):
    import preflight

    signals = []

    async def wait():
        return 2

    async def create(*args, **kwargs):
        assert kwargs["start_new_session"] is True
        return SimpleNamespace(pid=65530, returncode=2, wait=wait)

    monkeypatch.setattr(preflight.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(preflight.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    with pytest.raises(RuntimeError, match="Verify exited 2"):
        asyncio.run(preflight.run_verify(["mock"], {}, tmp_path / "verify.log", 1))
    assert signals == [(65530, preflight.signal.SIGTERM)]
