"""Acceptance-client accounting and evidence contracts, without a GPU or sockets."""

import copy
import importlib.util
import io
import json
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_path = Path(__file__).resolve().parents[2] / "tools/pd/check_running_pd.py"
_spec = importlib.util.spec_from_file_location("running_pd_checker", _path)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


def test_request_level_token_timing_includes_first_decode_pause():
    result = checker.token_metrics([0.5, 0.9, 1.1], 1.2)
    assert result["ttft_s"] == 0.5
    assert result["tpot_s"] == pytest.approx(0.3)
    assert result["first_decode_gap_s"] == pytest.approx(0.4)
    assert result["elapsed_s"] == 1.2
    assert checker.token_metrics([0.5], 0.6)["tpot_s"] is None
    assert checker.token_metrics([], 0.6)["ttft_s"] is None


def test_real_token_stream_is_timed_before_generator_execution():
    observed = {}

    def stream(ids, count, **kwargs):
        observed.update(kwargs)
        yield from (101, 102, 103)

    ticks = iter([10.0, 10.5, 10.9, 11.1, 11.2])
    result = checker.measure(
        SimpleNamespace(stream=stream),
        [1, 2],
        3,
        phase="test",
        timeout=30,
        stop=threading.Event(),
        clock=lambda: next(ticks),
    )
    assert result["ok"]
    assert result["token_ids"] == [101, 102, 103]
    assert result["ttft_s"] == 0.5
    assert result["tpot_s"] == pytest.approx(0.3)
    assert observed["ignore_eos"] is True
    assert observed["request_id"] == result["request_id"]


@pytest.mark.parametrize("kind", ["short", "late_error", "invalid", "timeout"])
def test_stream_failures_keep_partial_outputs_and_are_not_successes(kind):
    def stream(ids, count, **kwargs):
        if kind == "timeout":
            kwargs["cancel"].expired.set()
            raise InterruptedError("cancelled")
        yield 9
        if kind == "late_error":
            yield 10
            raise RuntimeError("retirement failed after final token")
        if kind == "invalid":
            yield "not a token ID"

    result = checker.measure(
        SimpleNamespace(stream=stream), [1], 2, phase="test", timeout=30, stop=threading.Event()
    )
    assert not result["ok"]
    assert (
        len(result["token_ids"]) == {"short": 1, "late_error": 2, "invalid": 1, "timeout": 0}[kind]
    )
    if kind == "timeout":
        assert result["error_type"] == "TimeoutError"


def test_failed_requests_remain_in_denominator_and_do_not_inflate_goodput():
    good = dict(ok=True, token_ids=[1, 2, 3], **checker.token_metrics([0.5, 1, 1.5], 1.6))
    bad = dict(
        ok=False,
        token_ids=[4],
        error_type="RemoteCapacityError",
        **checker.token_metrics([0.1], 0.2),
    )
    result = checker.summarize([good, bad], 2)
    assert result["failure_rate"] == 0.5
    assert result["successful_output_tokens_per_second"] == 1.5
    assert result["successful_requests_per_second"] == 0.5
    assert result["ttft_s"]["p50"] == 0.5
    assert result["errors"] == {"RemoteCapacityError": 1}


def health_pair():
    common = {
        "transfer_mode": "shm_dram",
        "layout": {"page_size": 16},
        "host_id": "host",
        "shm_pool": "relay",
        "decode_radix_cache": False,
        "shared_dram": {
            "mode": "shared_shm",
            "host_id": "host",
            "pool": "history",
            "spec": "canonical spec",
            "manifest": "/tmp/history.json",
        },
        "dram_cache": {
            "restored_tokens": 0,
            "local_hit_tokens": 0,
            "remote_hit_tokens": 0,
            "pull_fallbacks": 0,
        },
    }
    return [
        {**copy.deepcopy(common), "role": "prefill", "instance_id": "p"},
        {**copy.deepcopy(common), "role": "decode", "instance_id": "d"},
    ]


@pytest.mark.parametrize("change", ["layout", "host", "relay", "history", "missing", "radix"])
def test_mismatched_service_identity_fails_before_requests(change):
    workers = health_pair()
    if change == "layout":
        workers[1]["layout"]["page_size"] = 4
    elif change == "host":
        workers[1]["host_id"] = "other"
    elif change == "relay":
        workers[1]["shm_pool"] = "other"
    elif change == "history":
        workers[1]["shared_dram"]["pool"] = "other"
    elif change == "missing":
        del workers[0]["shared_dram"]["manifest"]
    else:
        workers[1]["decode_radix_cache"] = True
    with pytest.raises(ValueError):
        checker.validate_pair(workers)


@pytest.mark.parametrize(
    "restored,hits,fallbacks,status",
    [
        (32, 32, 0, "PASS"),
        (0, 0, 0, "FAIL"),
        (32, 0, 0, "FAIL"),
        (16, 16, 0, "FAIL"),
        (32, 32, 1, "FAIL"),
    ],
)
def test_history_needs_completed_recovery_counters_not_cached_pages_or_speed(
    restored, hits, fallbacks, status
):
    before = {"workers": health_pair()}
    after = copy.deepcopy(before)
    after["workers"][0]["dram_cache"].update(
        restored_tokens=restored, remote_hit_tokens=hits, pull_fallbacks=fallbacks
    )
    result = checker.cache_evidence(before, after, generated_pages=2, page_size=16)
    assert result["status"] == status
    after["workers"][1]["instance_id"] = "restarted"
    with pytest.raises(ValueError, match="restarted"):
        checker.cache_evidence(before, after, generated_pages=2, page_size=16)


def test_numa_observation_counts_real_headers_without_writing_payload(tmp_path):
    counts = {0: 2, 4: 1}
    manifest = SimpleNamespace(
        node_slots=counts,
        stride=4096,
        segment_name=lambda n: f"/history_{n}",
        segment_bytes=lambda n: 4096 * counts[n],
    )
    for node, states in ((0, [0, 2]), (4, [1])):
        data = bytearray(manifest.segment_bytes(node))
        for i, state in enumerate(states):
            struct.pack_into("<QQ", data, i * 4096, 1, state)
        (tmp_path / f"history_{node}").write_bytes(data)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = checker.read_numa_headers(manifest, directory=tmp_path)
    assert result["0"]["free_pages"] == result["0"]["ready_pages"] == 1
    assert result["4"]["staged_pages"] == 1
    assert all(p.read_bytes() == data for p, data in before.items())
    (tmp_path / "history_0").write_bytes(b"short")
    with pytest.raises(ValueError, match="size changed"):
        checker.read_numa_headers(manifest, directory=tmp_path)


@pytest.mark.parametrize("fail", [False, True])
def test_http_smoke_validates_server_usage_and_preserves_503_detail(monkeypatch, tmp_path, fail):
    from urllib.error import HTTPError

    args = checker.parser().parse_args(["--model", str(tmp_path / "model")])
    run = checker.Checker(args, tmp_path)
    monkeypatch.setattr(run, "idle", lambda: None)

    class Opener:
        def open(self, request, timeout):
            body = json.loads(request.data)
            assert body["temperature"] == 0 and body["ignore_eos"]
            assert request.full_url == "http://127.0.0.1:1940/v1/chat/completions"
            if fail:
                raise HTTPError(
                    request.full_url,
                    503,
                    "unavailable",
                    {},
                    io.BytesIO(b'{"detail":"missing ninja"}'),
                )
            return io.StringIO(
                json.dumps(
                    {
                        "model": str(args.model),
                        "usage": {"completion_tokens": 64},
                        "choices": [{"finish_reason": "length"}],
                    }
                )
            )

    monkeypatch.setattr(checker, "build_opener", lambda _: Opener())
    try:
        run.http_smoke()
        phase = run.report["phases"]["http"]
        assert phase["status"] == ("FAIL" if fail else "PASS")
        if fail:
            assert "missing ninja" in phase["error"]
    finally:
        run.close()


def test_failed_setup_still_writes_report_and_nonzero_exit(monkeypatch, tmp_path):
    def unavailable(self):
        raise OSError("Worker connection refused")

    monkeypatch.setattr(checker.Checker, "setup", unavailable)
    output = tmp_path / "results"
    code = checker.main(["--model", "/missing", "--output-dir", str(output)])
    assert code == 1
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "FAIL"
    assert "connection refused" in report["error"]
    assert (output / "requests.jsonl").exists()
    assert "FAIL" in (output / "report.md").read_text()


@pytest.mark.parametrize("strict", [False, True])
def test_full_client_workflow_reports_partial_numa_coverage_without_claiming_all_nodes(
    monkeypatch, tmp_path, strict
):
    from dataclasses import asdict

    from minisgl.disagg.prefix_hash import PrefixHashSpec
    from minisgl.disagg.protocol import KVLayout

    args = checker.parser().parse_args(
        [
            "--model",
            str(tmp_path / "model"),
            "--skip-http",
            "--numa-nodes",
            "0,4,7",
            "--input-tokens",
            "32",
            "--output-tokens",
            "8",
            "--requests",
            "4",
        ]
        + (["--require-all-numa-used"] if strict else [])
    )
    run = checker.Checker(args, tmp_path)
    workers = health_pair()
    for w in workers:
        w.update(
            free_rows=4,
            num_pages=64,
            protected_tokens=0,
            active_requests=0,
            load={"running_capacity": 4},
            transfer={"shm": {"registered_bytes": 8192}},
        )
    lock = threading.Lock()
    closed = []

    class History:
        def call(self, op):
            return {"ready_pages": 4, "staged_pages": 0, "readers": 0, "quarantined_pages": 0}

        def lookup_prefix(self, hashes):
            return [{"numa_id": 0 if i % 2 else 4} for i, _ in enumerate(hashes)]

        def close(self, *, drained):
            closed.append(("history", drained))

    class Client:
        def stream(self, ids, count, **kwargs):
            with lock:
                if len(ids) > 32:
                    workers[0]["dram_cache"]["restored_tokens"] += 32
                    workers[0]["dram_cache"]["remote_hit_tokens"] += 32
                if count == 33:
                    workers[1]["dram_cache"]["offloaded_tokens"] = 32
            yield from [(sum(ids) + i) % 1000 for i in range(count)]

        def close(self):
            closed.append("client")

    def setup():
        run.history, run.client = History(), Client()
        run.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()))
        run.spec = PrefixHashSpec.from_layout(asdict(KVLayout("a" * 64, "float32", 2, 1, 8, 16)))
        run.cache_input, run.cache_output, run.suffix = 32, 33, (20,)
        run.manifest = SimpleNamespace(node_slots={0: 4, 4: 4, 7: 4})
        run.initial = run.idle()

    def snapshot():
        with lock:
            return {"workers": copy.deepcopy(workers), "directory": run.history.call("health")}

    nodes = {
        str(n): {
            "capacity_pages": 4,
            "ready_pages": 2 if n != 7 else 0,
            "staged_pages": 0,
            "quarantined_pages": 0,
            "free_pages": 2 if n != 7 else 4,
        }
        for n in (0, 4, 7)
    }
    monkeypatch.setattr(run, "setup", setup)
    monkeypatch.setattr(run, "snapshot", snapshot)
    monkeypatch.setattr(checker, "read_numa_headers", lambda _: nodes)
    try:
        run.run()
        assert run.report["status"] == ("FAIL" if strict else "PASS")
        phases = run.report["phases"]
        assert phases["history"]["status"] == "PASS"
        assert phases["history"]["minimum_decode_generated_tokens"] == 32
        assert phases["concurrency_4"]["successful"] == 4
        assert phases["numa"]["status"] == ("FAIL" if strict else "PARTIAL")
        assert phases["numa"]["ready_nodes"] == [0, 4]
        assert not phases["numa"]["all_nodes_have_ready_pages"]
    finally:
        run.close()
    checker.write_report(run.report, tmp_path)
    records = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert len(records) == 16
    assert len({r["request_id"] for r in records}) == len(records)
    assert closed == ["client", ("history", True)]
