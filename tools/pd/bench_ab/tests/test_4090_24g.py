"""Measured-machine preset, CPU ownership, and no-burst controls; no CUDA required."""

import asyncio
import json
from dataclasses import replace

import pytest
from common import GIB, PROTOCOL, dump_json, model_geometry
from run_4090_24g import parse_args
from server_runner import Config, ServerRunner, resource_plan
from summarize import collect, write_report
from test_runner import planned  # noqa: F401
from test_workloads_reports import Tokenizer, record
from workload_client import LoadConfig, TokenFactory, run_e2


@pytest.mark.parametrize("stage", ["smoke", "pilot", "full", "stress"])
@pytest.mark.parametrize("model", ["qwen3-4b", "qwen3-8b"])
def test_preset_keeps_exact_hardware_budgets_and_disjoint_cpu_ownership(stage, model, tmp_path):
    args = parse_args(["--model-path", str(tmp_path), "--stage", stage, "--model-profile", model])
    config, load = Config.from_args(args), LoadConfig.from_args(args)
    assert config.gpu_numa_nodes == config.cpu_numa_nodes == (2, 0)
    assert config.history_nodes == (0, 2)
    assert config.worker_cpus == (tuple(range(16, 22)), tuple(range(1, 7)))
    assert config.frontend_cpus == (22, 23)
    assert config.b_transfer_mode == "shared_pool_handoff" and config.hash_workers == 2
    assert config.max_prefill_length == 4096 and config.max_running_requests == 32
    assert config.pd_dram_batch_pages == (64 if model == "qwen3-4b" else 8)
    assert load.prefix_count == (24 if model == "qwen3-4b" else 16)
    assert load.background_ready_tokens == 2
    assert config.e1_hbm_gib == (0.125 if stage == "smoke" else (4 if model == "qwen3-4b" else 3))
    assert config.dram_gib == (1 if stage == "smoke" else 16)
    assert load.background_streams == (
        2 if stage == "smoke" else (12 if model == "qwen3-4b" else 8)
    )
    if stage == "full":
        assert load.e1_concurrency == (1, 2, 4) and load.e1_requests == 192
        assert load.burst_qps == (0, 0.5, 1, 2) and load.e2_seconds == 120
    if stage == "pilot":
        assert args.experiments == "e0,e2" and load.e2_seconds == 30
        assert load.burst_qps == (
            (0, 0.25, 0.5, 1, 2, 4) if model == "qwen3-4b" else (0, 0.25, 0.5, 1, 2)
        )
    if stage == "stress":
        assert load.burst_qps == ((0, 2, 4, 8) if model == "qwen3-4b" else (0, 2, 4))


def test_explicit_user_overrides_win_over_machine_defaults(tmp_path):
    args = parse_args(
        [
            "--model-path",
            str(tmp_path),
            "--stage",
            "full",
            "--dram-gib",
            "12",
            "--background-streams",
            "6",
            "--b-transfer-mode",
            "shm_dram",
        ]
    )
    assert Config.from_args(args).dram_gib == 12
    assert Config.from_args(args).b_transfer_mode == "shm_dram"
    assert LoadConfig.from_args(args).background_streams == 6


def test_cpu_masks_reject_overlap_and_missing_frontend(tmp_path):
    for flags in (["--frontend-cpus", "21-23"], ["--frontend-cpus", ""]):
        args = parse_args(["--model-path", str(tmp_path), *flags])
        with pytest.raises(ValueError, match="CPU|together"):
            Config.from_args(args)


def test_affinity_commands_apply_to_both_groups_and_shared_pool_has_no_relay(planned, tmp_path):  # noqa: F811
    old, geometry, _ = planned
    config = Config.from_args(parse_args(["--model-path", str(old.model_path), "--stage", "full"]))
    topology = {
        "gpu_nodes": [2, 0],
        "cpu_nodes": [2, 0],
        "history_nodes": [0, 2],
        "frontend_cpus": [22, 23],
        "worker_cpus": config.worker_cpus,
    }
    plan = resource_plan(config, geometry, topology, "e1")
    assert plan["num_pages"] == 1820 and plan["num_pages"] * 16 == 29120
    assert plan["relay_registered_bytes"] == 0 and plan["history_registered_bytes"] <= 16 * GIB
    assert plan["dram_batch_pages"] == 64
    assert plan["dram_staging_bytes_per_gpu"] == 576 * 1024**2
    runner = ServerRunner(config, tmp_path, geometry=geometry, topology=topology)
    _, a = runner.commands("a", "e1")
    _, b = runner.commands("b", "e1")
    assert a[0][1][1] == "--physcpubind=16,17,18,19,20,21"
    assert a[1][1][1] == "--physcpubind=1,2,3,4,5,6"
    assert b[0][1][:2] == ["numactl", "--physcpubind=1,2,3,4,5,6,16,17,18,19,20,21"]
    assert b[1][1][b[1][1].index("--cpus") + 1] == "22,23"
    launcher = b[0][1]
    assert launcher[launcher.index("--pd-dram-batch-pages") + 1] == "64"


def test_preset_dry_run_without_device_probes(monkeypatch, planned, tmp_path):  # noqa: F811
    import run_all

    config, _, _ = planned
    output = tmp_path / "preview"

    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run must not probe devices or create a checkout")

    monkeypatch.setattr(run_all, "detect_topology", forbidden)
    monkeypatch.setattr(run_all, "ensure_sources", forbidden)
    args = parse_args(
        [
            "--model-path",
            str(config.model_path),
            "--stage",
            "full",
            "--dry-run",
            "--output-dir",
            str(output),
        ]
    )
    assert asyncio.run(run_all.execute(args)) == 0
    result = json.loads((output / "run.json").read_text())
    assert result["status"] == "DRY_RUN" and result["hardware_profile"] == "epyc7543-2x4090-24g"
    assert result["model_profile"] == "qwen3-4b"
    assert result["profile_stage"] == "full" and result["workload"]["background_ready_tokens"] == 2
    assert result["plans"]["b/e1"]["resources"]["relay_registered_bytes"] == 0


def test_qwen3_4b_explicit_head_dim_and_over_hbm_working_set(tmp_path):
    # Official Qwen3-4B: head_dim=128, even though hidden_size/heads is only 80.
    model = tmp_path / "Qwen3-4B"
    model.mkdir()
    dump_json(
        model / "config.json",
        {
            "model_type": "qwen3",
            "hidden_size": 2560,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 36,
            "head_dim": 128,
            "vocab_size": 151936,
        },
    )
    (model / "model.safetensors").write_bytes(b"CPU geometry fixture; never loaded")
    args = parse_args(["--model-path", str(model), "--stage", "full"])
    config, load = Config.from_args(args), LoadConfig.from_args(args)
    geometry = model_geometry(model)
    assert args.model_profile == "qwen3-4b"
    assert geometry["head_dim"] == 128 and geometry["bytes_per_token"] == 144 * 1024
    plan = resource_plan(config, geometry, {"gpu_nodes": [2, 0], "history_nodes": [0, 2]}, "e1")
    working_tokens = load.prefix_count * load.prefix_tokens
    working_bytes = working_tokens * geometry["bytes_per_token"]
    assert working_bytes == 13.5 * GIB
    assert 2 * plan["hbm_kv_bytes_per_gpu"] < working_bytes < plan["history_registered_bytes"]
    longest = load.prefix_tokens + load.suffix_max + load.e1_output
    assert max(load.e1_concurrency) * longest <= plan["num_pages"] * config.page_size
    assert (
        resource_plan(config, geometry, {"gpu_nodes": [2, 0], "history_nodes": [0, 2]}, "e2")[
            "num_pages"
        ]
        is None
    )


def test_report_records_model_profile_and_actual_geometry(tmp_path):
    dump_json(
        tmp_path / "run.json",
        {
            "status": "DRY_RUN",
            "model_profile": "qwen3-4b",
            "config": {"model_path": "/mount/Qwen3-4B", "e1_hbm_gib": 4, "pd_dram_batch_pages": 64},
            "geometry": {"bytes_per_token": 144 * 1024},
        },
    )
    write_report(tmp_path)
    report = (tmp_path / "report.md").read_text()
    assert "qwen3-4b" in report and "/mount/Qwen3-4B" in report and "144.00 KiB/token" in report
    assert "内部复制块：64 页" in report


def test_copy_block_override_and_invalid_zero_rejected(tmp_path):
    args = parse_args(["--model-path", str(tmp_path), "--pd-dram-batch-pages", "32"])
    assert Config.from_args(args).pd_dram_batch_pages == 32
    args = parse_args(["--model-path", str(tmp_path), "--pd-dram-batch-pages", "0"])
    with pytest.raises(ValueError, match="batch-pages"):
        Config.from_args(args)


def test_zero_qps_has_no_arrivals_and_negative_rates_are_invalid():
    factory, load = TokenFactory(Tokenizer(), 1), LoadConfig()
    assert factory.e2_bursts(load, 0) == []
    for rate in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            factory.e2_bursts(load, rate)


@pytest.mark.parametrize("rate", [0, 500])
def test_second_token_barrier_precedes_bursts_and_zero_rate_has_only_background(
    monkeypatch, tmp_path, rate
):
    import workload_client

    async def run():
        first, second = asyncio.Event(), asyncio.Event()
        bursts = []

        async def health(*args, **kwargs):
            return {"protocol": PROTOCOL, "status": "ready"}

        async def measured(url, job, *, phase, origin, on_first=None, on_token=None, **kwargs):
            if phase == "measure" and job.cohort == "background":
                on_first()
                on_token(0)
                first.set()
                await second.wait()
                on_token(1)
            if phase == "measure" and job.cohort == "burst":
                assert second.is_set()
                bursts.append(job.key)
            await asyncio.sleep(0.002)
            return {**record(cohort=job.cohort), "phase": phase}

        monkeypatch.setattr(workload_client, "idle_health", health)
        monkeypatch.setattr(workload_client, "measure", measured)
        load = replace(
            LoadConfig(),
            background_streams=2,
            background_input=16,
            background_output=4,
            background_ready_tokens=2,
            burst_min=32,
            burst_max=64,
            burst_output=4,
            e2_seconds=0.03,
            burst_qps=(rate,),
        )
        task = asyncio.create_task(
            run_e2("http://mock", TokenFactory(Tokenizer(), 1), load, group="b", output=tmp_path)
        )
        try:
            await asyncio.wait_for(first.wait(), 1)
            await asyncio.sleep(0.005)
            assert not bursts and not task.done()
            second.set()
            await asyncio.wait_for(task, 2)
        finally:
            second.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert bool(bursts) == bool(rate)

    asyncio.run(run())
    phase = json.loads((tmp_path / "phases.json").read_text())[0]
    assert phase["background_ready_tokens"] == 2
    if rate == 0:
        assert phase["scheduled_bursts"] == 0
        rows = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
        assert {r["cohort"] for r in rows} == {"background"}


def test_report_normalizes_each_groups_tpot_against_its_own_zero_qps(tmp_path):
    for group, base in (("a", 0.01), ("b", 0.02)):
        directory = tmp_path / group / "e2"
        directory.mkdir(parents=True)
        rows = []
        for level in (0, 1):
            item = {
                **record(cohort="background"),
                "level": str(level),
                "itl_list": [base * (1 + level)],
            }
            item["token_times_s"] = [0.1, 0.1 + base * (1 + level)]
            rows.append(item)
        (directory / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        dump_json(
            directory / "phases.json",
            [
                {
                    "phase": "measure",
                    "level": str(level),
                    "elapsed_s": 1,
                    "window_start_s": 0,
                    "window_end_s": 1,
                }
                for level in (0, 1)
            ],
        )
    rows, _ = collect(tmp_path)
    for row in rows:
        if row["cohort"] == "background":
            assert row["window_tpot_p95_vs_no_burst"] == pytest.approx(1 + float(row["level"]))
