"""Measured 48-GiB preset: placement, real planner, capacity and dry-run."""

import asyncio
import json

import pytest
from common import GIB
from run_4090_48g import parse_args
from server_runner import Config, ServerRunner, resource_plan
from test_runner import planned  # noqa: F401
from workload_client import LoadConfig


def topology(config):
    return {
        "gpu_nodes": config.gpu_numa_nodes,
        "cpu_nodes": config.cpu_numa_nodes,
        "history_nodes": config.history_nodes,
        "worker_cpus": config.worker_cpus,
        "frontend_cpus": config.frontend_cpus,
    }


@pytest.mark.parametrize("stage", ["smoke", "pilot", "full", "stress"])
def test_measured_placement_and_stage_budgets(stage, tmp_path):
    args = parse_args(["--model-path", str(tmp_path), "--stage", stage])
    config, load = Config.from_args(args), LoadConfig.from_args(args)
    assert args.model_profile == "qwen3-8b"
    assert args.hardware_profile == "2x4090-48g-numa3-4"
    assert config.gpu_numa_nodes == (3, 4) and config.cpu_numa_nodes == (3, 7)
    assert config.history_nodes == (3, 4)
    assert config.worker_cpus == (tuple(range(25, 31)), tuple(range(56, 62)))
    assert config.frontend_cpus == (62, 63)
    assert config.hash_workers == 2 and config.max_running_requests == 64
    assert config.pd_stream_workers == 256 and config.pd_handoff_queue_size == 64
    assert config.b_transfer_mode == "shared_pool_handoff"
    assert config.max_prefill_length == 8192 and config.pd_dram_batch_pages == 128
    assert load.background_ready_tokens == 2
    assert config.e1_hbm_gib == (0.125 if stage == "smoke" else 8)
    assert config.dram_gib == (1 if stage == "smoke" else 32)
    assert load.prefix_count == (16 if stage == "smoke" else 48)
    assert load.background_streams == (2 if stage == "smoke" else 12)
    if stage == "full":
        assert load.e1_concurrency == (4, 8, 12) and load.e1_requests == 192
        assert load.burst_qps == (0, 0.5, 1, 2) and load.e2_seconds == 120
    if stage == "pilot":
        assert args.experiments == "e0,e2" and load.e2_seconds == 30
        assert load.burst_qps == (0, 0.25, 0.5, 1, 2, 4)
    if stage == "stress":
        assert load.e1_concurrency == (16, 32) and load.e1_requests == 128
        assert load.burst_qps == (0, 2, 4, 8) and load.e2_seconds == 60


def test_e1_exceeds_a_hbm_but_fits_pool_and_twelve_longest_requests(planned):  # noqa: F811
    old, geometry, _ = planned
    args = parse_args(["--model-path", str(old.model_path), "--stage", "full"])
    config, load = Config.from_args(args), LoadConfig.from_args(args)
    plan = resource_plan(config, geometry, topology(config), "e1")
    assert geometry["bytes_per_token"] == 144 * 1024
    assert plan["num_pages"] == 3640 and plan["num_pages"] * 16 == 58240
    assert plan["dram_batch_pages"] == 128
    assert plan["dram_staging_bytes_per_gpu"] == 1152 * 1024**2
    assert plan["relay_registered_bytes"] == 0
    working = load.prefix_count * load.prefix_tokens * geometry["bytes_per_token"]
    assert working == 27 * GIB
    assert 2 * plan["hbm_kv_bytes_per_gpu"] < working < plan["history_registered_bytes"] <= 32 * GIB
    longest = load.prefix_tokens + load.suffix_max + load.e1_output
    assert max(load.e1_concurrency) * longest == 56832 <= plan["num_pages"] * config.page_size
    assert 16 * longest > plan["num_pages"] * config.page_size  # Explicit capacity stress.


def test_d_cpu_node_differs_from_gpu_memory_node_for_both_groups(planned, tmp_path):  # noqa: F811
    old, geometry, _ = planned
    config = Config.from_args(parse_args(["--model-path", str(old.model_path), "--stage", "full"]))
    runner = ServerRunner(config, tmp_path, geometry=geometry, topology=topology(config))
    _, a = runner.commands("a", "e1")
    _, b = runner.commands("b", "e1")
    assert a[0][1][1:3] == ["--physcpubind=25,26,27,28,29,30", "--membind=3"]
    assert a[1][1][1:3] == ["--physcpubind=56,57,58,59,60,61", "--membind=4"]
    launcher, frontend = [c[1] for c in b]
    assert launcher[1] == "--physcpubind=25,26,27,28,29,30,56,57,58,59,60,61"
    assert launcher[launcher.index("--prefill-cpu-numa-nodes") + 1] == "3"
    assert launcher[launcher.index("--decode-cpu-numa-nodes") + 1] == "7"
    assert launcher[launcher.index("--pd-shared-dram-numa-nodes") + 1] == "3,4"
    assert launcher[launcher.index("--pd-dram-batch-pages") + 1] == "128"
    assert frontend[frontend.index("--cpus") + 1] == "62,63"
    e2, b2 = runner.commands("b", "e2")
    assert e2["num_pages"] is None and "--num-pages" not in b2[0][1]
    _, a2 = runner.commands("a", "e2")
    assert "--num-pages" not in a2[0][1]


def test_real_dry_run_preserves_model_budget_and_nonlocal_d_cpu(monkeypatch, planned, tmp_path):  # noqa: F811
    import run_all

    old, _, _ = planned
    output = tmp_path / "preview"

    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run must not probe devices or prepare checkouts")

    monkeypatch.setattr(run_all, "detect_topology", forbidden)
    monkeypatch.setattr(run_all, "ensure_sources", forbidden)
    args = parse_args(
        [
            "--model-path",
            str(old.model_path),
            "--stage",
            "full",
            "--dry-run",
            "--output-dir",
            str(output),
        ]
    )
    assert asyncio.run(run_all.execute(args)) == 0
    result = json.loads((output / "run.json").read_text())
    assert result["status"] == "DRY_RUN" and result["model_profile"] == "qwen3-8b"
    assert result["hardware_profile"] == "2x4090-48g-numa3-4"
    assert result["config"]["cpu_numa_nodes"] == [3, 7]
    assert result["workload"]["prefix_count"] == 48
    assert result["plans"]["b/e1"]["resources"]["dram_staging_bytes_per_gpu"] == 1152 * 1024**2
    assert "qwen3-8b" in (output / "report.md").read_text()


def test_explicit_budget_and_workload_overrides_win(tmp_path):
    args = parse_args(
        [
            "--model-path",
            str(tmp_path),
            "--stage",
            "full",
            "--dram-gib",
            "24",
            "--e1-hbm-gib",
            "6",
            "--prefix-count",
            "32",
            "--e1-concurrency",
            "4,8",
            "--background-streams",
            "8",
            "--pd-dram-batch-pages",
            "64",
        ]
    )
    config, load = Config.from_args(args), LoadConfig.from_args(args)
    assert config.dram_gib == 24 and config.e1_hbm_gib == 6
    assert config.pd_dram_batch_pages == 64
    assert (
        load.prefix_count == 32 and load.e1_concurrency == (4, 8) and load.background_streams == 8
    )


def test_frontend_cannot_overlap_d_worker_cpus(tmp_path):
    args = parse_args(["--model-path", str(tmp_path), "--frontend-cpus", "61-63"])
    with pytest.raises(ValueError, match="disjoint"):
        Config.from_args(args)
