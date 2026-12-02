"""P2 source leases, atomic output reservations, and private-page isolation."""

from uuid import uuid4
from dataclasses import asdict

import pytest
from minisgl.disagg.fragment_index import FragmentIndexConfig
from minisgl.disagg.control import StartRequest
from minisgl.disagg.pool_handoff_protocol import HandoffDescriptorV2
from minisgl.disagg.prefix_hash import PrefixHashSpec, hash_page
from minisgl.disagg.protocol import KVLayout
from minisgl.disagg.shared_dram_directory import SharedDramDirectory
from minisgl.disagg.shared_dram_pool import FREE, QUARANTINED, READY, SharedPage
from test_shared_dram_directory import HeaderPool, digest


LAYOUT = KVLayout("a" * 64, "bfloat16", 2, 1, 4, 16)
DOMAIN = PrefixHashSpec.from_layout(asdict(LAYOUT)).domain_id
SOURCE = tuple(range(256))


def directory(count=128, *, clock=None, enabled=True):
    pool = HeaderPool({0: count})
    pool.manifest.page_size = 16
    pool.manifest.page_bytes = 512
    pool.manifest.host_id = "test-host"
    pool.manifest.cache_namespace = "default"
    kwargs = {"clock": clock} if clock is not None else {}
    result = SharedDramDirectory(
        pool, handoff_pin_fraction=1.0,
        fragment_config=FragmentIndexConfig(enabled=enabled), **kwargs,
    )
    result.bind_domain(DOMAIN)
    return result


def seed(d, tokens=SOURCE, owner="seed"):
    parent, pages = bytes.fromhex(DOMAIN), []
    for start in range(0, len(tokens) // 16 * 16, 16):
        parent = hash_page(parent, tokens[start:start + 16], 16)
        result = d.allocate_write(parent.hex(), 0, owner)
        if result["status"] == "duplicate":
            page = d.entries[parent.hex()].page
        else:
            page = SharedPage.from_object(result["page"])
            d.commit_write(page.numa_id, page.slot_id, page.generation, page.page_hash)
        pages.append(page)
    return pages


def registered(d, tokens=SOURCE, owner="seed"):
    pages = seed(d, tokens, owner)
    records = d.register_fragments("source", tokens, pages, DOMAIN, owner)
    return pages, records


def reserve(d, tokens=SOURCE, *, owner="p", prefix=(), transfer_id=None):
    matches = d.lookup_fragments(tokens, DOMAIN, len(prefix) * 16, 0)
    return d.begin_recompute_handoff(
        transfer_id or str(uuid4()), tokens, matches, prefix, 0, owner,
    )


def handoff_descriptor(d, result):
    record = d.handoffs[result["handoff_pin_token"]]
    return HandoffDescriptorV2(
        StartRequest(record.transfer_id, 0, record.prompt_ids, 4, True), LAYOUT, 1, None,
        tuple(SharedPage.from_object(p) for p in result["pages"]),
        SharedPage.from_object(result["tail"]) if result["tail"] else None,
        record.tail_tokens, result["handoff_pin_token"], d.pool.manifest.host_id,
        d.pool.manifest.name, DOMAIN, {}, page_kinds=record.page_kinds,
    )


def test_source_registration_requires_exact_ready_full_hash_bound_pages():
    d = directory()
    pages = seed(d)
    with pytest.raises(ValueError, match="EXACT"):
        d.register_fragments("bad", SOURCE, pages, DOMAIN, "seed", cache_policy="REQUEST_ONLY")
    with pytest.raises(ValueError, match="hash"):
        d.register_fragments("bad", tuple(reversed(SOURCE)), pages, DOMAIN, "seed")
    staged = d.allocate_write(digest(999), 0, "seed")["page"]
    with pytest.raises(ValueError):
        d.register_fragments("bad", SOURCE, [SharedPage.from_object(staged), *pages[1:]], DOMAIN, "seed")
    assert d.fragment_catalog.health()["records"] == 0
    records = d.register_fragments("good", SOURCE, pages, DOMAIN, "other-registrar")
    assert len(records) == 1 and records[0].source_start == 0
    assert len(d.lookup_fragments(SOURCE, DOMAIN, 0, 0)) == 1


def test_disabled_catalog_cannot_allocate_recompute_resources():
    d = directory(enabled=False)
    pages = seed(d)
    assert d.register_fragments("source", SOURCE, pages, DOMAIN, "seed") == ()
    assert d.lookup_fragments(SOURCE, DOMAIN) == ()
    with pytest.raises(ValueError, match="disabled"):
        reserve(d)
    assert d.health()["fragment_source_reserved_pages"] == 0


def test_unique_sources_are_counted_once_and_released_before_output_commit():
    d = directory()
    source_pages, _ = registered(d)
    result = reserve(d, SOURCE + SOURCE)
    assert result["status"] == "allocated"
    assert len(result["source_pages"]) == 16
    assert all(p["lease_id"] == result["grant_id"] for p in result["source_pages"])
    assert d.health()["fragment_source_reserved_pages"] == 16
    assert d.health()["handoff_reserved_pages"] == 32
    assert all(d.slots[p.numa_id, p.slot_id].refcount == 1 for p in source_pages)
    # Ordinary unpin cannot release this independent source grant.
    d.unpin(result["source_pages"][:1], "p")
    assert d.health()["fragment_source_reserved_pages"] == 16
    with pytest.raises(ValueError, match="owner"):
        d.finish_fragment_reads(result["grant_id"], "other", drained=True)
    with pytest.raises(ValueError, match="drain"):
        d.finish_fragment_reads(result["grant_id"], "p", drained=False)
    d.finish_fragment_reads(result["grant_id"], "p", drained=True)
    d.finish_fragment_reads(result["grant_id"], "p", drained=True)
    assert d.health()["fragment_source_reserved_pages"] == 0
    assert d.health()["handoff_reserved_pages"] == 32
    d.release_handoff(result["handoff_pin_token"], "p")
    assert d.health()["temporary_pages"] == d.health()["handoff_reserved_pages"] == 0


@pytest.mark.parametrize("tail", [0, 5])
def test_private_whole_pages_and_tail_never_publish_and_all_recycle(tail):
    d = directory()
    pages, _ = registered(d)
    target = SOURCE + tuple(range(900, 900 + tail))
    result = reserve(d, target)
    token = result["handoff_pin_token"]
    outputs = [SharedPage.from_object(p) for p in result["pages"]]
    if result["tail"]:
        outputs.append(SharedPage.from_object(result["tail"]))
    for page in outputs:
        with pytest.raises(ValueError, match="temporary"):
            d.commit_write(page.numa_id, page.slot_id, page.generation, page.page_hash)
        with pytest.raises(ValueError, match="temporary"):
            d.abort_write(page.numa_id, page.slot_id, page.generation, page.page_hash)
    d.commit_and_pin(token, "p")
    assert all(d.lookup_prefix([p.page_hash]) == [] for p in outputs)
    assert all(d.pin_prefix([p.page_hash], "ordinary") == [] for p in outputs)
    with pytest.raises(ValueError):
        d.register_fragments("polluted", SOURCE, outputs[:16], DOMAIN, "p")
    d.adopt_handoff(token, "proxy")
    record = d.handoffs[token]
    d.claim_handoff_v2(token, "decode", handoff_descriptor(d, result))
    d.release_handoff(token, "proxy")
    assert d.health()["temporary_pages"] == 16 + bool(tail)
    d.read_handoff_done(token, "decode")
    assert all(d.pool.header(p.numa_id, p.slot_id) == (p.generation, FREE) for p in outputs)
    assert d.health()["fragment_source_reserved_pages"] == 16
    assert d.health()["handoff_reserved_pages"] == d.health()["temporary_pages"] == 0
    d.finish_fragment_reads(result["grant_id"], "p", drained=True)
    assert len(d.entries) == len(pages)


def test_exact_output_prefix_is_read_only_and_protected_independently():
    d = directory()
    pages, _ = registered(d)
    result = reserve(d, SOURCE + SOURCE, prefix=pages)
    assert result["pages"][:16] == [p.to_object() for p in pages]
    assert result["write_indices"] == list(range(16, 32))
    assert all(d.entries[p.page_hash].refcount == 2 for p in pages)
    d.finish_fragment_reads(result["grant_id"], "p", drained=True)
    assert all(d.entries[p.page_hash].refcount == 1 for p in pages)
    d.release_handoff(result["handoff_pin_token"], "p")
    assert all(d.entries[p.page_hash].refcount == 0 for p in pages)


def test_stale_hint_or_changed_target_cannot_take_partial_source_refs():
    d = directory()
    pages, _ = registered(d)
    matches = d.lookup_fragments(SOURCE, DOMAIN)
    with pytest.raises(ValueError, match="token"):
        d.begin_recompute_handoff(str(uuid4()), tuple(reversed(SOURCE)), matches, (), 0, "p")
    d._drop(d.entries[pages[-1].page_hash])
    assert d.fragment_catalog.health()["records"] == 0
    with pytest.raises(ValueError, match="stale"):
        d.begin_recompute_handoff(str(uuid4()), SOURCE, matches, (), 0, "p")
    assert d.health()["fragment_source_reserved_pages"] == d.health()["readers"] == 0


def test_allocation_failure_rolls_back_source_prefix_and_private_page_refs(monkeypatch):
    d = directory()
    pages, _ = registered(d)
    original = d._allocate_entry
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(1)
        return None if len(calls) == 2 else original(*args, **kwargs)

    monkeypatch.setattr(d, "_allocate_entry", fail_second)
    assert reserve(d)["status"] == "busy"
    health = d.health()
    assert health["fragment_source_reserved_pages"] == health["handoff_reserved_pages"] == 0
    assert health["temporary_pages"] == health["staged_pages"] == health["readers"] == 0
    assert len(d.entries) == len(pages)


def test_combined_watermark_blocks_ordinary_handoff_and_counts_source_wait():
    now = [0.0]
    d = directory(64, clock=lambda: now[0])
    registered(d)
    first, second = reserve(d), reserve(d, owner="p2")
    assert first["status"] == second["status"] == "allocated"
    request_id = str(uuid4())
    assert d.begin_handoff(request_id, [digest(900)], 0, 0, "ordinary") == {"status": "busy"}
    now[0] = 0.125
    assert d.begin_handoff(request_id, [digest(900)], 0, 0, "ordinary") == {"status": "busy"}
    assert d.health()["fragment_source_busy_count"] == 2
    assert d.health()["fragment_source_busy_wait_ms"] == pytest.approx(125.0)
    d.finish_fragment_reads(first["grant_id"], "p", drained=True)
    now[0] = 0.25
    normal = d.begin_handoff(request_id, [digest(900)], 0, 0, "ordinary")
    assert normal["status"] == "allocated"
    assert d.health()["fragment_source_busy_wait_ms"] == pytest.approx(250.0)


def test_recompute_source_watermark_reason_and_single_request_overflow():
    d = directory(64)
    registered(d)
    first = reserve(d)
    old = d.begin_handoff(str(uuid4()), [digest(901)], 0, 0, "other")
    assert old["status"] == "allocated"
    assert reserve(d, owner="p2") == {"status": "busy", "reason": "source_watermark"}
    assert d.health()["fragment_source_busy_count"] == 1
    with pytest.raises(ValueError, match="watermark"):
        reserve(d, SOURCE * 4)
    d.finish_fragment_reads(first["grant_id"], "p", drained=True)


def test_disconnect_quarantines_outputs_and_retains_sources_until_dma_fence():
    d = directory()
    pages, _ = registered(d)
    result = reserve(d, SOURCE + (999,))
    outputs = [SharedPage.from_object(p) for p in result["pages"]]
    outputs.append(SharedPage.from_object(result["tail"]))
    d.disconnect_owner("p")
    assert all(d.pool.header(p.numa_id, p.slot_id)[1] == QUARANTINED for p in outputs)
    assert d.health()["fragment_source_reserved_pages"] == 16
    d.disconnect_owner("p", process_dead=True)
    assert not d.handoffs and d.health()["fragment_source_reserved_pages"] == 0
    assert d.health()["temporary_pages"] == d.health()["readers"] == 0
    assert all(d.pool.header(p.numa_id, p.slot_id)[1] == READY for p in pages)


def test_source_owner_stays_p_after_output_adoption_and_proxy_death():
    d = directory()
    registered(d)
    result = reserve(d)
    token = result["handoff_pin_token"]
    d.commit_and_pin(token, "p")
    d.adopt_handoff(token, "proxy")
    d.disconnect_owner("proxy", process_dead=True)
    assert d.health()["handoff_reserved_pages"] == 0
    assert d.health()["fragment_source_reserved_pages"] == 16
    d.disconnect_owner("p", drained=True)
    assert d.health()["fragment_source_reserved_pages"] == 0


def test_claim_protects_sources_from_self_eviction_at_exact_capacity():
    d = directory(32)
    pages, _ = registered(d)
    result = reserve(d)
    assert result["status"] == "allocated"
    assert all(d.pool.header(p.numa_id, p.slot_id) == (p.generation, READY) for p in pages)
    assert d.health()["fragment_source_reserved_pages"] == 16
