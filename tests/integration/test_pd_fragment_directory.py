"""P2 uses real POSIX SHM, socket RPCs and process death; no GPU inference."""

import multiprocessing
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

import pytest
from minisgl.disagg.control import Channel
from minisgl.disagg.control import StartRequest
from minisgl.disagg.pool_handoff_protocol import HandoffDescriptorV2
from minisgl.disagg.protocol import KVLayout
from minisgl.disagg.fragment_copy import FragmentReadRelease
from minisgl.disagg.fragment_index import FragmentIndexConfig
from minisgl.disagg.numa import host_id
from minisgl.disagg.prefix_hash import PrefixHashSpec, prepare_prefix
from minisgl.disagg.shared_dram_directory import SharedDramClient, SharedDramDirectory, SharedDramServer
from minisgl.disagg.shared_dram_pool import SharedDramManifest, SharedDramPool, SharedPage
from test_pd_shared_history import until


@contextmanager
def fragment_pool(*, enabled=True):
    with tempfile.TemporaryDirectory(prefix="msgl-fragment-") as root:
        layout = {
            "model_fingerprint": "a" * 64, "dtype": "bfloat16", "layers": 2,
            "kv_heads": 1, "head_dim": 4, "tp_rank": 0, "tp_size": 1,
            "packing": "kv-layer-token-head-dim-le", "quantization": "none", "page_size": 16,
        }
        spec = PrefixHashSpec.from_layout(layout)
        manifest = SharedDramManifest(
            name=f"minisgl_fragment_test_{uuid4().hex}", host_id=host_id(),
            page_bytes=512, page_size=16, cache_namespace="default", node_slots={0: 128},
            worker_numa={"p": 0, "d": 0}, directory_socket=str(Path(root) / "d.sock"),
            secret=uuid4().hex,
        ).validate()
        pool = SharedDramPool(manifest, create=True, initialize=False)
        with ExitStack() as cleanup:
            cleanup.callback(pool.close)
            directory = SharedDramDirectory(pool, fragment_config=FragmentIndexConfig(enabled=enabled))
            server = SharedDramServer(directory)
            cleanup.callback(server.close)
            writer = SharedDramClient(manifest, domain_id=spec.domain_id)
            cleanup.callback(writer.close, drained=True)
            yield pool, directory, server, writer, spec


def seed(pool, writer, spec):
    tokens = tuple(range(256))
    allocations = writer.allocate(tuple(prepare_prefix(tokens, spec).digests()), 0)
    pages = tuple(SharedPage.from_object(row["page"]) for row in allocations)
    for i, page in enumerate(pages):
        pool.tensor(page.numa_id, page.slot_id, pool.manifest.page_bytes).fill_(i + 1)
    writer.written(pages)
    records = writer.register_fragments("source", tokens, pages)
    assert len(records) == 1
    return tokens, pages


def target(source):
    return (900,) * 16 + source + (901,) * 5


def test_socket_claim_release_is_independent_of_forward_and_output_lifetime():
    with fragment_pool() as (pool, directory, _, writer, spec):
        source, pages = seed(pool, writer, spec)
        ids = target(source)
        p = SharedDramClient(pool.manifest, domain_id=spec.domain_id)
        proxy = SharedDramClient(pool.manifest, domain_id=spec.domain_id)
        d = SharedDramClient(pool.manifest, domain_id=spec.domain_id)
        try:
            matches = p.lookup_fragments(ids)
            assert [m.target_start for m in matches] == [16]
            plan = p.begin_recompute_handoff(str(uuid4()), ids, matches)
            assert plan["status"] == "allocated"
            claimed_sources = tuple(SharedPage.from_object(row) for row in plan["source_pages"])
            assert [int(pool.view(page)[0]) for page in claimed_sources] == list(range(1, 17))
            assert directory.health()["fragment_source_reserved_pages"] == 16
            assert directory.health()["temporary_pages"] == 18
            ready = threading.Event()
            event = type("Event", (), {"query": lambda self: ready.is_set()})()
            release = FragmentReadRelease(p, plan["grant_id"], event, resources=(claimed_sources,))
            assert not release.poll()
            ready.set()  # CPU stand-in for H2D completion, before any forward.
            until(release.poll)
            assert release.close(timeout=1)
            assert directory.health()["fragment_source_reserved_pages"] == 0
            assert directory.health()["handoff_reserved_pages"] == 18

            output = [*plan["pages"], *([plan["tail"]] if plan["tail"] else [])]
            for row in output:
                page = SharedPage.from_object(row)
                pool.view(page).fill_(222)
            token = plan["handoff_pin_token"]
            p.call("commit_and_pin", handoff_pin_token=token)
            proxy.call("handoff_adopt", handoff_pin_token=token)
            record = directory.handoffs[token]
            descriptor = HandoffDescriptorV2(
                request=StartRequest(record.transfer_id, 0, ids, 4, True),
                layout=KVLayout("a" * 64, "bfloat16", 2, 1, 4, 16),
                first_token_id=1, eos_token_id=31,
                pages=tuple(SharedPage.from_object(p) for p in plan["pages"]),
                tail=SharedPage.from_object(plan["tail"]), tail_tokens=len(ids) % 16,
                handoff_pin_token=token, host_id=pool.manifest.host_id, pool=pool.manifest.name,
                domain_id=spec.domain_id, timings={}, cache_policy="REQUEST_ONLY",
                page_kinds=tuple(plan["page_kinds"]), recompute_policy_version=1,
                diagnostics={"version": 1})
            d.call("handoff_claim_v2", descriptor=descriptor.to_object())
            proxy.call("handoff_release", handoff_pin_token=token)
            assert directory.health()["temporary_pages"] == 18
            assert writer.lookup_prefix([pages[0].page_hash])
            assert writer.lookup_prefix([plan["pages"][0]["page_hash"]]) == []
            d.call("handoff_read_done", handoff_pin_token=token)
            assert directory.health()["temporary_pages"] == 0
            assert directory.health()["handoff_reserved_pages"] == 0
            assert [int(pool.tensor(p.numa_id, p.slot_id, 512)[0]) for p in pages] == list(range(1, 17))
        finally:
            for client in (p, proxy, d):
                client.close(drained=True)


def test_joint_watermark_reports_source_pressure_and_recovers_after_h2d():
    with fragment_pool() as (pool, directory, _, writer, spec):
        source, _ = seed(pool, writer, spec)
        ids = target(source)
        matches = writer.lookup_fragments(ids)
        first = writer.begin_recompute_handoff(str(uuid4()), ids, matches)
        transfer = str(uuid4())
        busy = writer.begin_recompute_handoff(transfer, ids, matches)
        assert busy["status"] == "busy" and busy["reason"] == "source_watermark"
        assert directory.health()["fragment_source_busy_count"] == 1
        writer.finish_fragment_reads(first["grant_id"])
        second = writer.begin_recompute_handoff(transfer, ids, matches)
        assert second["status"] == "allocated"
        assert directory.health()["fragment_source_busy_wait_ms"] >= 0
        for plan in (first, second):
            writer.finish_fragment_reads(plan["grant_id"])
            writer.call("handoff_release", handoff_pin_token=plan["handoff_pin_token"])
        assert directory.health()["fragment_source_reserved_pages"] == 0
        assert directory.health()["temporary_pages"] == 0


def _fragment_reader(encoded, domain_id, ids, pipe):
    manifest = SharedDramManifest.from_json(encoded)
    pool = SharedDramPool(manifest)
    client = SharedDramClient(manifest, domain_id=domain_id)
    try:
        matches = client.lookup_fragments(ids)
        plan = client.begin_recompute_handoff(str(uuid4()), ids, matches)
        values = [int(pool.view(SharedPage.from_object(row))[0]) for row in plan["source_pages"]]
        pipe.send((plan, values))
        pipe.recv()  # Parent terminates this process while it owns reservations.
    finally:
        client.close(drained=False)
        pool.close()
        pipe.close()


def test_live_socket_loss_retains_dma_refs_then_verified_process_exit_reclaims():
    with fragment_pool() as (pool, directory, server, writer, spec):
        source, _ = seed(pool, writer, spec)
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_fragment_reader,
                              args=(pool.manifest.to_json(), spec.domain_id, target(source), child))
        process.start()
        child.close()
        try:
            assert parent.poll(15), "fragment reader did not claim"
            plan, values = parent.recv()
            assert values == list(range(1, 17))
            source_owner = next(owner for owner in server.owners if owner != writer.reader_id)
            directory.disconnect_owner(source_owner)  # No process-death or drained proof.
            assert directory.health()["fragment_source_reserved_pages"] == 16
            assert directory.health()["temporary_pages"] == 18
            process.terminate()
            process.join(10)
            assert not process.is_alive()
            until(lambda: directory.health()["fragment_source_reserved_pages"] == 0,
                  step=server.reap)
            assert directory.health()["temporary_pages"] == 0
            assert directory.health()["handoff_reserved_pages"] == 0
            assert writer.lookup_fragments(target(source))
            assert plan["handoff_pin_token"] not in directory.handoffs
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)
            parent.close()


def test_directory_feature_remains_disabled_without_explicit_configuration():
    with fragment_pool(enabled=False) as (_, directory, _, writer, _):
        assert writer.lookup_fragments(tuple(range(256))) == ()
        assert directory.health()["fragment_source_reserved_pages"] == 0
        with pytest.raises(ValueError, match="disabled"):
            writer.begin_recompute_handoff(str(uuid4()), tuple(range(256)), ())


@pytest.mark.parametrize("operation", ["recompute_begin", "fragment_reads_done"])
def test_lost_reply_replays_one_atomic_grant_or_one_source_release(monkeypatch, operation):
    with fragment_pool() as (pool, directory, _, writer, spec):
        source, _ = seed(pool, writer, spec)
        ids = target(source)
        matches = writer.lookup_fragments(ids)
        plan = None
        if operation == "fragment_reads_done":
            plan = writer.begin_recompute_handoff(str(uuid4()), ids, matches)
        original = Channel.send
        dropped = threading.Event()

        def lose_one_ack(channel, message):
            result = message.get("result")
            expected = (isinstance(result, dict) and "grant_id" in result
                        if operation == "recompute_begin" else result is True)
            if message.get("status") == "ok" and expected and not dropped.is_set():
                dropped.set()
                channel.socket.close()
                raise ConnectionError("injected reply loss after server sequence commit")
            return original(channel, message)

        monkeypatch.setattr(Channel, "send", lose_one_ack)
        if operation == "recompute_begin":
            plan = writer.begin_recompute_handoff(str(uuid4()), ids, matches)
            assert directory.health()["fragment_source_reserved_pages"] == 16
        else:
            assert writer.finish_fragment_reads(plan["grant_id"])
            assert directory.health()["fragment_source_reserved_pages"] == 0
        assert dropped.is_set()
        assert directory.health()["active_handoffs"] == 1
        assert directory.health()["temporary_pages"] == 18
        assert directory.health()["handoff_reserved_pages"] == 18
        assert writer.finish_fragment_reads(plan["grant_id"])
        assert writer.finish_fragment_reads(plan["grant_id"])
        writer.call("handoff_release", handoff_pin_token=plan["handoff_pin_token"])
        assert directory.health()["readers"] == directory.health()["temporary_pages"] == 0
