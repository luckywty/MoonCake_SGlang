"""Handoff credits, atomic publication, and non-scanning eviction indices."""

import hashlib
import time
from uuid import uuid4

import pytest
from minisgl.disagg.shared_dram_directory import SharedDramDirectory, SharedDramServer
from minisgl.disagg.shared_dram_pool import READY, SharedPage
from test_shared_dram_directory import HeaderPool, allocate, commit, digest


def directory(count=16, **kwargs):
    pool = HeaderPool({0: count})
    pool.manifest.page_size = 16
    return SharedDramDirectory(pool, **kwargs)


def begin(d, hashes, tail=0, owner="p"):
    return d.begin_handoff(str(uuid4()), hashes, tail, 0, owner)


def test_commit_pins_every_page_and_tail_has_no_hash_index():
    d = directory()
    plan = begin(d, [digest(1), digest(2)], 5)
    token = plan["handoff_pin_token"]
    record = d.handoffs[token]
    assert len(d.entries) == 2 and record.tail.page.page_hash not in d.entries
    assert d.health()["staged_pages"] == 3
    assert d.lookup_prefix([digest(1)]) == []
    d.commit_and_pin(token, "p")
    assert all(e.state == READY and e.refcount == 1 for e in (*record.pages, record.tail))
    assert not d.evictable
    d.adopt_handoff(token, "proxy")
    d.release_handoff(token, "p")
    assert d.health()["readers"] == 3
    d.claim_handoff(token, "d", record.transfer_id, plan["pages"], plan["tail"])
    d.release_handoff(token, "proxy")
    assert d.health()["temporary_pages"] == 1
    assert all(e.refcount == 1 for e in (*record.pages, record.tail))
    d.read_handoff_done(token, "d")
    assert d.health()["readers"] == d.health()["temporary_pages"] == 0
    assert len(d.evictable) == len(d.entries) == 2
    d.release_handoff(token, "proxy")
    d.read_handoff_done(token, "d")


def test_watermark_and_staged_abort_return_all_credits():
    d = directory(8)
    page = allocate(d, 1)
    commit(d, page)
    plan = begin(d, [digest(1), digest(2)], 1)
    assert plan["write_indices"] == [1]
    assert d.entries[digest(1)].refcount == 1
    assert begin(d, [digest(3), digest(4)]) == {"status": "busy"}
    assert d.health()["handoff_reserved_pages"] == 3
    d.release_handoff(plan["handoff_pin_token"], "p")
    assert d.health()["handoff_reserved_pages"] == d.health()["readers"] == 0
    assert d.health()["staged_pages"] == d.health()["temporary_pages"] == 0
    assert len(d.entries) == 1
    with pytest.raises(ValueError, match="watermark"):
        begin(d, [digest(i) for i in range(5)])


def test_claim_checks_generation_and_process_exit_is_a_fence():
    d = directory()
    plan = begin(d, [digest(1)], 3)
    token = plan["handoff_pin_token"]
    d.commit_and_pin(token, "p")
    d.adopt_handoff(token, "proxy")
    record = d.handoffs[token]
    stale = [{**plan["pages"][0], "generation": 99}]
    with pytest.raises(ValueError, match="stale"):
        d.claim_handoff(token, "d", record.transfer_id, stale, plan["tail"])
    d.claim_handoff(token, "d", record.transfer_id, plan["pages"], plan["tail"])
    d.disconnect_owner("proxy", process_dead=True)
    d.disconnect_owner("d")
    assert d.health()["readers"] == 2
    d.disconnect_owner("d", process_dead=True)
    assert not d.handoffs and d.health()["temporary_pages"] == 0


@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_15000_page_health_and_eviction_never_iterate_entries(policy):
    d = directory(15000, policy=policy)
    for i in range(15000):
        key = hashlib.sha256(str(i).encode()).hexdigest()
        page = SharedPage.from_object(d.allocate_write(key, 0, "seed")["page"])
        commit(d, page)
    oldest = next(iter(d.evictable))

    class NoIteration(dict):
        def values(self):
            raise AssertionError("full entries scan")

        def items(self):
            raise AssertionError("full entries scan")

        def __iter__(self):
            raise AssertionError("full entries scan")

    d.entries = NoIteration(d.entries)
    start = time.perf_counter()
    for _ in range(5000):
        assert d.health()["ready_pages"] == 15000
    health_seconds = time.perf_counter() - start
    start = time.perf_counter()
    page = allocate(d, 15001)
    elapsed = time.perf_counter() - start
    assert oldest not in d.entries
    assert d.health()["ready_pages"] == 14999 and d.health()["staged_pages"] == 1
    commit(d, page)
    assert health_seconds < 2.0
    print(
        f"{policy}: 15000 pages, health mean={health_seconds / 5000 * 1e6:.2f}us; eviction={elapsed * 1e6:.2f}us"
    )


def test_only_explicit_health_rpc_computes_health():
    d = directory()
    server = SharedDramServer.__new__(SharedDramServer)
    server.directory = d
    original = d.health

    def forbidden():
        raise AssertionError("metadata RPC must not compute health")

    d.health = forbidden
    reply = server._dispatch("p", {"op": "allocate", "hashes": [digest(1)], "preferred_numa_id": 0})
    assert "health" not in reply and reply["result"][0]["status"] == "allocated"
    d.health = original
    assert server._dispatch("p", {"op": "health"})["result"]["staged_pages"] == 1
