"""Real SHM/TCP/HTTP/SSE with a CPU model; never GPU preflight evidence."""

import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
import uvicorn
from pd_cache_reference import cpu_radix_compare  # noqa: F401
from test_pd_pool_handoff import live_services
from test_pd_recompute_batch import accurate_outputs
from test_pd_recompute_handoff import SOURCE, TARGET, complete, recompute_cluster
from test_pd_shared_history import until
from test_pd_shm import fake_cuda  # noqa: F401
from tools.pd.bench_ab.common import get_json, http_request, sse_data
from tools.pd.bench_recompute import run_system
from tools.pd.bench_recompute.system_server import SharedPoolBackend, create_app
from tools.pd.bench_recompute.system_workload import SystemCase


CASE = SystemCase("cpu-nonprefix", SOURCE, TARGET, ((0, 16, 256),), cohort="nonprefix")


def install_joint_cpu_forward(p, directory, calls):
    """Reuse the actual CPU attention engine; its fixture deliberately has no RoPE."""
    def forward(batch, plans):
        until(lambda: directory.health()["fragment_source_reserved_pages"] == 0)
        calls.append((batch.size, tuple(plan.ratio for plan in plans)))
        result = p.s.engine.forward_batch(batch, None)
        for row, req in enumerate(batch.reqs):
            p.s.token_pool[req.table_idx, req.cached_len] = result.next_tokens_gpu[row]
        return result

    p.s.recompute_forward_batch = forward


@contextmanager
def http_frontend(p, d):
    """Run real Worker control connections and Uvicorn on ephemeral ports."""
    with live_services(p, d) as (prefill, decode):
        args = SimpleNamespace(prefill=prefill, decode=decode, max_seq_len=512,
            max_inflight_requests=4, stream_workers=8, timeout=5)
        backend = SharedPoolBackend(args)
        listener = socket.create_server(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(create_app(backend, args), log_level="error",
                                              access_log=False, lifespan="on"))
        failures = []

        def serve():
            try:
                server.run(sockets=[listener])
            except BaseException as error:
                failures.append(error)

        thread = threading.Thread(target=serve, name="p5-cpu-http", daemon=True)
        thread.start()
        try:
            until(lambda: server.started or failures)
            assert not failures
            assert backend.p_health["device"]["type"] == backend.d_health["device"]["type"] == "cpu"
            yield backend, url
        finally:
            server.should_exit = True
            thread.join(8)
            listener.close()
            assert not thread.is_alive() and not failures, failures


def client_args(url, *, count=4):
    args = run_system.build_parser().parse_args([
        "--group", "b", "--url", url, "--workload", str(Path("unused.jsonl")),
        "--output-dir", "unused-output", "--enable-recompute", "--output-tokens", str(count),
        "--timeout", "5"])
    return args


def policy():
    return {"ratio": 1.0, "check_layer": 1, "min_hit_tokens": 256, "policy_version": 1}


def source_snapshot(p, pool, directory):
    hints = p.dram_pool.client.lookup_fragments(SOURCE)
    record = directory.fragment_catalog.get(hints[0].record_id)
    return [(page, pool.tensor(page.numa_id, page.slot_id, pool.manifest.page_bytes).clone())
            for page in record.pages]


def assert_idle(p, d, backend, directory):
    until(lambda: not p.contexts and not d.contexts and not backend.active)
    health = directory.health()
    assert health["fragment_source_reserved_pages"] == health["fragment_source_refs"] == 0
    assert health["handoff_reserved_pages"] == health["temporary_pages"] == 0
    assert not directory.handoffs
    assert p.s.table_manager.available_size == d.s.table_manager.available_size == 4


def assert_source_read_only(pool, snapshots):
    for page, expected in snapshots:
        assert torch.equal(pool.tensor(page.numa_id, page.slot_id, pool.manifest.page_bytes), expected)


def test_real_shm_tcp_http_sse_measure_preserves_actual_v2_and_cpu_identity(cpu_radix_compare):  # noqa: F811
    expected = accurate_outputs(TARGET)
    with recompute_cluster() as (p, d, directory, pool, _):
        complete(p, d, SOURCE)
        snapshots, calls = source_snapshot(p, pool, directory), []
        install_joint_cpu_forward(p, directory, calls)
        with http_frontend(p, d) as (backend, url):
            async def exercise():
                args = client_args(url)
                state = await get_json(url + "/health", timeout=5)
                # This CPU integration seam cannot pass the production GPU preflight.
                with pytest.raises(ValueError, match="distinct CUDA"):
                    run_system.validate_health(state, args)
                origin = time.perf_counter()
                return await run_system.measure(url, CASE, args, origin=origin,
                    job_id="real-http", phase="measure", policy=policy())

            result = asyncio.run(exercise())
            assert result["ok"], result
            assert result["token_ids"] == expected and len(result["token_times_s"]) == 4
            assert result["token_times_s"] == sorted(result["token_times_s"])
            assert result["metadata"]["handoff_version"] == 2
            assert result["metadata"]["cache_policy"] == "REQUEST_ONLY"
            metrics = result["metadata"]["diagnostics"]["metrics"]
            assert metrics["matched_tokens"] == 256 and metrics["batch_size"] == 1
            assert metrics["relocated_matches"] == 1 and calls == [(1, (1.0,))]
            payloads = result["metadata"]["copy_payloads"]
            for name, tokens in (("fragment_restore", 256), ("prefill_offload", len(TARGET)),
                                 ("decode_install", len(TARGET))):
                counts = payloads[name]
                assert counts["payload_bytes"] == tokens * p.s.layout.bytes_per_token
                assert counts["local_payload_bytes"] + counts["remote_payload_bytes"] == counts["payload_bytes"]
            assert {"t_p_prefill", "t_p_d2h_commit", "t_proxy_d_queue",
                    "t_d_h2d_install", "t_d_step2"} <= set(result["timings"])
            assert all(value >= 0 for value in result["timings"].values())
            assert_idle(p, d, backend, directory)
            assert_source_read_only(pool, snapshots)


def test_real_cpu_v1_fallback_reason_survives_optional_envelope(cpu_radix_compare):  # noqa: F811
    with recompute_cluster() as (p, d, directory, pool, _):
        complete(p, d, SOURCE)
        case = SystemCase("cpu-nohit", SOURCE, (23,) * len(TARGET), (), cohort="nohit")
        with http_frontend(p, d) as (backend, url):
            result = asyncio.run(run_system.measure(url, case, client_args(url),
                origin=time.perf_counter(), job_id="fallback", phase="measure", policy=policy()))
            assert result["ok"], result
            assert result["metadata"]["handoff_version"] == 1
            diagnostics = result["metadata"]["diagnostics"]
            assert diagnostics["fallback_reason"]
            assert diagnostics["metrics"]["matched_tokens"] == 0
            assert_idle(p, d, backend, directory)


def test_accurate_reference_recomputes_cached_target_without_reusing_or_publishing_kv(cpu_radix_compare):  # noqa: F811
    expected = accurate_outputs(TARGET)
    with recompute_cluster() as (p, d, directory, pool, _):
        complete(p, d, SOURCE)
        complete(p, d, TARGET)
        snapshots = source_snapshot(p, pool, directory)
        history = set(directory.entries)
        hits = d.stats["decode_cache_hit_requests"]
        forwards = []
        original = p.s.engine.forward_batch

        def observe(batch, args):
            forwards.extend((req.cached_len, req.device_len, req.cache_policy) for req in batch.reqs)
            return original(batch, args)

        p.s.engine.forward_batch = observe
        with http_frontend(p, d) as (backend, url):
            result = asyncio.run(run_system.measure(url, CASE, client_args(url),
                origin=time.perf_counter(), job_id="cold-reference", phase="r1_reference", policy=None))
            assert result["ok"], (result.get("error_type"), result.get("error"))
            assert result["token_ids"] == expected
            assert forwards == [(0, len(TARGET), "REQUEST_ONLY")]
            assert result["metadata"]["diagnostics"]["metrics"]["accurate_full_prefill_tokens"] == len(TARGET)
            assert result["metadata"]["requested_policy"] is None
            payloads = result["metadata"]["copy_payloads"]
            assert "exact_prefix_restore" not in payloads and "fragment_restore" not in payloads
            for name in ("prefill_offload", "decode_install"):
                assert payloads[name]["payload_bytes"] == len(TARGET) * p.s.layout.bytes_per_token
            assert d.stats["decode_cache_hit_requests"] == hits
            assert_idle(p, d, backend, directory)
            assert set(directory.entries) == history
            assert_source_read_only(pool, snapshots)


def test_real_http_forward_error_keeps_failure_and_reclaims_all_request_resources(cpu_radix_compare):  # noqa: F811
    with recompute_cluster() as (p, d, directory, pool, _):
        complete(p, d, SOURCE)
        snapshots = source_snapshot(p, pool, directory)
        free = p.s.cache_manager.available_size

        def fail(batch, plans):
            raise RuntimeError("injected P5 joint forward error")

        p.s.recompute_forward_batch = fail
        with http_frontend(p, d) as (backend, url):
            result = asyncio.run(run_system.measure(url, CASE, client_args(url),
                origin=time.perf_counter(), job_id="real-error", phase="measure", policy=policy()))
            assert not result["ok"] and "injected P5 joint forward error" in result["error"]
            assert result["token_ids"] == []
            assert_idle(p, d, backend, directory)
            assert p.s.cache_manager.available_size == free
            assert_source_read_only(pool, snapshots)


def test_real_http_disconnect_cancels_decode_and_releases_frontend_admission(cpu_radix_compare, monkeypatch):  # noqa: F811
    with recompute_cluster() as (p, d, directory, pool, _):
        complete(p, d, SOURCE)
        snapshots, calls = source_snapshot(p, pool, directory), []
        install_joint_cpu_forward(p, directory, calls)
        # Let D install but hold its next forward so the HTTP disconnect is in-flight.
        monkeypatch.setattr(d, "_decode", lambda: None)
        with http_frontend(p, d) as (backend, url):
            async def cancel_then_reuse_id():
                args = client_args(url, count=16)
                task = asyncio.create_task(run_system.measure(url, CASE, args,
                    origin=time.perf_counter(), job_id="real-cancel", phase="measure", policy=policy()))
                deadline = time.monotonic() + 5
                while not any(ctx.phase == "decode" for ctx in list(d.contexts.values())):
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.005)
                await asyncio.sleep(0.02)
                task.cancel()
                with pytest.raises(asyncio.CancelledError) as cancelled:
                    await task
                partial = cancelled.value.partial_record
                assert partial["cancelled"] and len(partial["token_ids"]) == 1
                while p.contexts or d.contexts or backend.active:
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.005)
                # A leaked frontend admission entry would return HTTP 429.
                # Worker replay protection separately rejects this retired ID.
                payload = {"prompt_token_ids": list(TARGET), "max_tokens": 1, "temperature": 0,
                    "ignore_eos": True, "stream": True, "request_id": partial["request_id"],
                    "recompute_policy": policy()}
                async with http_request(url + "/v1/chat/completions", method="POST",
                    body=json.dumps(payload).encode(), timeout=5,
                    headers={"Content-Type": "application/json"}) as reply:
                    assert reply.status == 200
                    items = [item async for item in sse_data(reply.chunks())]
                assert items[-1] == "[DONE]" and "duplicate shared-pool request" in items[0], items
                payload["request_id"] = str(uuid4())
                async with http_request(url + "/v1/chat/completions", method="POST",
                    body=json.dumps(payload).encode(), timeout=5,
                    headers={"Content-Type": "application/json"}) as reply:
                    assert reply.status == 200
                    fresh_items = [item async for item in sse_data(reply.chunks())]
                assert fresh_items[-1] == "[DONE]" and all("error" not in item for item in fresh_items)
                return partial

            asyncio.run(cancel_then_reuse_id())
            assert_idle(p, d, backend, directory)
            assert_source_read_only(pool, snapshots)
