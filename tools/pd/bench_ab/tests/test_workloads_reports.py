import asyncio
import copy
import csv
import json
import time
from dataclasses import replace

import pytest
from common import PROTOCOL, dump_json, token_digest
from preflight import compare_gate
from summarize import cache_delta, percentile, summarize, write_report
from token_server import validate_request
from workload_client import LoadConfig, TokenFactory, run_e1, run_e2


class Tokenizer:
    all_special_ids = [0, 1]

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]


def test_exact_24_independent_4k_prefixes_zipf_suffix_lengths_and_reproducibility():
    factory, config = TokenFactory(Tokenizer(), 17), LoadConfig()
    prefixes = factory.prefixes(config)
    assert len(prefixes) == 24 and all(len(p) == 4096 for p in prefixes)
    assert len({tuple(p[:16]) for p in prefixes}) == 24
    jobs = factory.e1_jobs(config, "c4", 96, prefixes)
    replay = TokenFactory(Tokenizer(), 17).e1_jobs(config, "c4", 96)
    assert [j.ids for j in jobs] == [j.ids for j in replay]
    for job in jobs:
        assert job.ids[:4096] == prefixes[job.metadata["prefix_id"]]
        assert 256 <= len(job.ids) - 4096 <= 512 and job.count == 128
    assert prefixes != TokenFactory(Tokenizer(), 18).prefixes(config)
    short = replace(config, prefix_tokens=16, suffix_min=1, suffix_max=1)
    draws = factory.e1_jobs(short, "distribution", 4096)
    assert sum(j.metadata["prefix_id"] == 0 for j in draws) > 5 * sum(
        j.metadata["prefix_id"] == 23 for j in draws
    )


def test_poisson_bursts_are_open_loop_deterministic_and_have_exact_lengths():
    config, factory = LoadConfig(), TokenFactory(Tokenizer(), 99)
    bursts = factory.e2_bursts(config, 2)
    assert bursts == factory.e2_bursts(config, 2)
    offsets = [t for t, _ in bursts]
    assert len(offsets) > 20 and all(0 < t < 60 for t in offsets)
    assert all(a < b for a, b in zip(offsets, offsets[1:]))
    assert len({round(b - a, 6) for a, b in zip(offsets, offsets[1:])}) > 10
    assert all(
        4096 <= len(j.ids) <= 8192 and j.count == 64 and j.cohort == "burst" for _, j in bursts
    )
    assert len({tuple(j.ids[:16]) for _, j in bursts}) == len(bursts)


def test_e0_has_twenty_short_long_cases_and_reports_first_raw_id_divergence():
    factory = TokenFactory(Tokenizer(), 42)
    jobs = factory.gate(LoadConfig())
    assert len(jobs) == 20 and all(len(j.ids) < 256 for j in jobs[:10])
    assert all(1024 <= len(j.ids) <= 4096 for j in jobs[10:])
    a = [
        {"case": j.key, "prompt_sha256": token_digest(j.ids), "token_ids": [1, 2, 3], "ok": True}
        for j in jobs
    ]
    b = copy.deepcopy(a)
    assert compare_gate(a, b)["exact_match_rate"] == 1
    b[4]["token_ids"][1] = 9
    result = compare_gate(a, b)
    assert result["status"] == "FAIL" and result["exact_match_rate"] == 0.95
    assert result["cases"][4]["first_divergence_0based"] == 1
    b[0]["prompt_sha256"] = "different input"
    with pytest.raises(ValueError, match="different token-ID"):
        compare_gate(a, b)


def record(ok=True, cohort="all"):
    return {
        "ok": ok,
        "cohort": cohort,
        "phase": "measure",
        "level": "4",
        "ttft": 0.1,
        "tpot": 0.2,
        "e2e": 0.6,
        "itl_list": [0.1, 0.3],
        "token_times_s": [0.1, 0.2, 0.5],
        "input_tokens": 16,
        "output_tokens": 3,
        "client_lag_s": 0,
        **({"error_type": "busy"} if not ok else {}),
    }


def test_summary_counts_failures_in_denominator_and_success_only_goodput():
    good, bad = record(), record(False)
    result = summarize([good, bad], {"elapsed_s": 2})
    assert result["attempted"] == 2 and result["successful"] == 1 and result["failure_rate"] == 0.5
    assert result["output_tok_per_s"] == 1.5 and result["req_per_s"] == 0.5
    assert result["itl_max_ms"] == 300 and result["tpot_p95_ms"] == 200
    assert result["errors"] == {"busy": 1}
    assert percentile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert summarize([], {"elapsed_s": 1})["ttft_p99_ms"] is None


def test_handoff_stage_statistics_keep_completed_phases_from_failed_requests():
    good, failed = record(), record(False)
    good.update(t_p_prefill=0.1, t_proxy_d_queue=0.2, t_d_step2=0.01)
    failed.update(t_p_prefill=0.3, t_proxy_d_queue=1.0)
    result = summarize([good, failed], {"elapsed_s": 2})
    assert result["t_p_prefill_p50_ms"] == pytest.approx(200)
    assert result["t_proxy_d_queue_samples"] == 2
    assert result["t_d_step2_samples"] == 1
    assert result["t_d_step2_p95_ms"] == pytest.approx(10)
    assert result["t_d_h2d_install_p95_ms"] is None


def test_window_summary_counts_actual_tokens_and_keeps_request_tpot_separate():
    result = summarize([record()], {"elapsed_s": 2, "window_start_s": 0.15, "window_end_s": 0.45})
    assert result["window_output_tok_per_s"] == pytest.approx(1 / 0.3)
    assert result["window_itl_max_ms"] == pytest.approx(300)
    assert result["window_tpot_p95_ms"] == pytest.approx(200)


def test_cache_fraction_is_not_mislabeled_as_directory_hit_rate():
    before = {
        "workers": [
            {"instance_id": "p", "dram_cache": {"restored_tokens": 0}},
            {"instance_id": "d", "dram_cache": {"restored_tokens": 0}},
        ]
    }
    after = copy.deepcopy(before)
    after["workers"][0]["dram_cache"]["restored_tokens"] = 16
    result = cache_delta({"before": before, "after": after}, [record(), record()])
    assert result["p_dram_restore_input_fraction"] == 0.5 and result["dram_lookup_hit_rate"] is None
    after["workers"][1]["instance_id"] = "restarted"
    with pytest.raises(ValueError, match="restarted"):
        cache_delta({"before": before, "after": after}, [])


def test_markdown_csv_separate_background_bursts_and_exclude_warmup(tmp_path):
    dump_json(tmp_path / "run.json", {"status": "COMPLETE", "config": {"smoke": True}})
    for group in ("a", "b"):
        directory = tmp_path / group / "e2"
        directory.mkdir(parents=True)
        background, burst = record(cohort="background"), record(cohort="burst")
        burst.update(ttft=1, tpot=0.01)
        warm = {**record(), "phase": "warmup", "ttft": 999}
        (directory / "requests.jsonl").write_text(
            "\n".join(json.dumps(r) for r in (background, burst, warm))
        )
        dump_json(directory / "phases.json", [{"phase": "measure", "level": "4", "elapsed_s": 2}])
    rows = write_report(tmp_path)
    assert len(rows) == 6 and all(r["ttft_p99_ms"] < 999000 for r in rows)
    bg = next(r for r in rows if r["group"] == "b" and r["cohort"] == "background")
    burst = next(r for r in rows if r["group"] == "b" and r["cohort"] == "burst")
    assert bg["tpot_p95_ms"] == 200 and burst["ttft_p95_ms"] == 1000
    assert "background" in (tmp_path / "report.md").read_text()
    with (tmp_path / "metrics.csv").open() as output:
        assert sum(r["cohort"] == "background" for r in csv.DictReader(output)) == 2


@pytest.mark.parametrize("change", ["eos", "temperature", "length", "token", "request_id"])
def test_adapter_rejects_unsupported_or_length_changing_requests(change):
    body = {
        "prompt_token_ids": [2, 3],
        "max_tokens": 3,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "request_id": "12345678-1234-4234-8234-123456789abc",
    }
    if change == "eos":
        body["ignore_eos"] = False
    elif change == "temperature":
        body["temperature"] = 0.5
    elif change == "length":
        body["max_tokens"] = 100
    elif change == "token":
        body["prompt_token_ids"] = [True]
    else:
        body["request_id"] = None
    with pytest.raises(ValueError):
        validate_request(body, max_seq_len=16, vocab_size=100)


@pytest.mark.parametrize(
    "rid,valid",
    [
        ("12345678-1234-4234-8234-123456789abc", True),
        ("00000000-0000-0000-0000-000000000000", True),
        ("12345678123442348234123456789abc", False),
        ("12345678-1234-4234-8234-123456789ABC", False),
        ("{12345678-1234-4234-8234-123456789abc}", False),
        ("urn:uuid:12345678-1234-4234-8234-123456789abc", False),
        ("not-a-uuid", False),
        ("", False),
        (None, False),
        (123, False),
    ],
)
def test_adapter_uuid_contract_matches_real_start_request(rid, valid):
    from minisgl.disagg.control import StartRequest

    body = {
        "prompt_token_ids": [2, 3],
        "max_tokens": 3,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "request_id": rid,
    }
    if valid:
        assert validate_request(body, max_seq_len=16, vocab_size=100) == ([2, 3], 3, rid)
        assert StartRequest(rid, 0, (2, 3), 3, True).transfer_id == rid
    else:
        with pytest.raises(ValueError):
            validate_request(body, max_seq_len=16, vocab_size=100)
        with pytest.raises(ValueError):
            StartRequest(rid, 0, (2, 3), 3, True)


@pytest.mark.parametrize("experiment", ["e1", "e2"])
def test_complete_workload_orchestration_without_gpu_or_sockets(monkeypatch, tmp_path, experiment):
    import workload_client

    async def health(*args, **kwargs):
        return {"status": "ready", "protocol": PROTOCOL}

    async def measured(
        url, job, *, group, experiment, level, phase, origin, on_first=None, on_token=None, **kwargs
    ):
        if on_first:
            on_first()
        if on_token:
            on_token(0)
            on_token(1)
        await asyncio.sleep(0.001)
        t = time.perf_counter() - origin
        return {
            **record(cohort=job.cohort),
            "phase": phase,
            "level": str(level),
            "job": job.key,
            "prompt_sha256": token_digest(job.ids),
            "token_times_s": [t, t + 0.0001],
            "group": group,
            "experiment": experiment,
        }

    monkeypatch.setattr(workload_client, "idle_health", health)
    monkeypatch.setattr(workload_client, "measure", measured)
    config = LoadConfig(
        prefix_tokens=16,
        suffix_min=8,
        suffix_max=16,
        e1_requests=8,
        e1_concurrency=(4,),
        background_streams=2,
        background_input=16,
        background_output=4,
        burst_min=32,
        burst_max=64,
        e2_seconds=0.03,
        burst_qps=(100,),
    )
    factory = TokenFactory(Tokenizer(), 1)
    asyncio.run(
        (run_e1 if experiment == "e1" else run_e2)(
            "http://mock", factory, config, group="b", output=tmp_path
        )
    )
    records = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    phases = json.loads((tmp_path / "phases.json").read_text())
    assert records and any(r["phase"] == "warmup" for r in records)
    if experiment == "e1":
        measured = [r for r in records if r["phase"] == "measure"]
        assert len(measured) == 8
        assert [r["phase"] for r in phases] == ["warmup", "prime", "warmup", "measure"]
    else:
        assert {r["cohort"] for r in records} == {"background", "burst"}
        assert phases[0]["window_end_s"] - phases[0]["window_start_s"] == pytest.approx(0.03)
        assert phases[0]["background_broken"] == 0
