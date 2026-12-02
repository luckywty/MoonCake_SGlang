"""Bounded content hints never prove source ownership or approximate equality."""

from dataclasses import replace

import pytest
from minisgl.disagg.fragment_index import (
    FragmentCatalog,
    FragmentIndexConfig,
    FragmentMatch,
    FragmentRecord,
)
from minisgl.disagg.shared_dram_pool import SharedPage


DOMAIN = "a" * 64
TOKENS = tuple(range(1000, 1256))


def record(name="source", *, tokens=TOKENS, node=0, start=0, slot=0, domain=DOMAIN):
    pages = tuple(SharedPage(f"{slot + i + 1:064x}", node, slot + i, 1) for i in range(16))
    return FragmentRecord(name, domain, name, start, tokens, pages)


def catalog(**kwargs):
    return FragmentCatalog(FragmentIndexConfig(enabled=True, **kwargs))


def test_default_off_keeps_empty_catalog_and_no_hits():
    c = FragmentCatalog(FragmentIndexConfig())
    assert not c.register(record())
    assert c.get("source") is None
    assert c.lookup_candidates(TOKENS, DOMAIN) == ()
    assert c.health()["enabled"] is False
    assert c.health()["records"] == c.health()["page_keys"] == 0


@pytest.mark.parametrize("kwargs", [
    {"enabled": 1}, {"max_records": 0}, {"max_sources_per_digest": True},
    {"max_candidates": -1}, {"max_prompt_tokens": 0},
    {"query_budget_ms": 0}, {"query_budget_ms": float("inf")},
])
def test_configuration_rejects_unbounded_or_invalid_values(kwargs):
    with pytest.raises(ValueError):
        FragmentIndexConfig(**kwargs)


def test_record_and_match_serialization_are_strict_and_round_trip():
    r = record()
    assert FragmentRecord.from_object(r.to_object()) == r
    match = FragmentMatch(r.record_id, 0, 16)
    assert FragmentMatch.from_object(match.to_object()) == match
    with pytest.raises(ValueError):
        FragmentRecord.from_object({**r.to_object(), "extra": True})
    with pytest.raises(ValueError):
        FragmentMatch.from_object({**match.to_object(), "length": 16})
    with pytest.raises(ValueError):
        FragmentMatch.from_object({**match.to_object(), "extra": True})


@pytest.mark.parametrize("change", [
    {"source_start": 16}, {"source_start": True}, {"token_ids": TOKENS[:-1]},
    {"token_ids": (True,) + TOKENS[1:]}, {"token_ids": list(TOKENS)},
    {"domain_id": "other"}, {"record_id": ""}, {"source_id": "x" * 257},
])
def test_record_requires_full_aligned_immutable_source_metadata(change):
    with pytest.raises(ValueError):
        replace(record(), **change)


def test_record_rejects_partial_pages_leases_and_duplicate_physical_pages():
    r = record()
    for pages in (r.pages[:-1], (replace(r.pages[0], lease_id="lease"),) + r.pages[1:],
                  (r.pages[0],) * 16):
        with pytest.raises(ValueError):
            replace(r, pages=pages)


def test_page_aligned_queries_and_domain_isolation():
    c = catalog()
    c.register(record())
    assert c.lookup_candidates((99,) * 16 + TOKENS, DOMAIN) == (
        FragmentMatch("source", 0, 16),
    )
    for offset in (1, 15, 17):
        assert c.lookup_candidates((99,) * offset + TOKENS, DOMAIN) == ()
    assert c.lookup_candidates(TOKENS, "b" * 64) == ()


def test_exact_prefix_is_not_reused_and_same_source_can_match_twice():
    c = catalog()
    c.register(record(start=256))
    assert c.lookup_candidates(TOKENS * 2, DOMAIN) == (
        FragmentMatch("source", 256, 0), FragmentMatch("source", 256, 256),
    )
    assert c.lookup_candidates(TOKENS * 2, DOMAIN, exact_prefix_length=256) == (
        FragmentMatch("source", 256, 256),
    )
    assert c.lookup_candidates(TOKENS, DOMAIN, exact_prefix_length=256) == ()


def test_matching_never_trusts_rolling_fingerprint_alone():
    # For a base-257 rolling polynomial, +1 and -257 on adjacent tokens
    # collide exactly. A final full-token comparison must reject this hint.
    changed = (TOKENS[0] + 1, TOKENS[1] - 257) + TOKENS[2:]
    c = catalog()
    c.register(record(tokens=changed))
    assert c.lookup_candidates(TOKENS, DOMAIN) == ()


def test_overlapping_targets_are_greedily_deduplicated():
    tokens = (7,) * 256
    c = catalog()
    c.register(record(tokens=tokens))
    assert c.lookup_candidates((7,) * 512, DOMAIN) == (
        FragmentMatch("source", 0, 0), FragmentMatch("source", 0, 256),
    )


def test_source_selection_prefers_local_then_stable_identity():
    for reverse in (False, True):
        c = catalog()
        records = [record("z", node=0), record("a", node=1), record("b", node=1)]
        for r in reversed(records) if reverse else records:
            c.register(r)
        assert c.lookup_candidates(TOKENS, DOMAIN)[0].record_id == "a"
        assert c.lookup_candidates(TOKENS, DOMAIN, preferred_numa_id=0)[0].record_id == "z"
        assert c.lookup_candidates(TOKENS, DOMAIN, preferred_numa_id=1)[0].record_id == "a"


def test_registration_replay_is_idempotent_and_conflicting_id_rejected():
    c = catalog()
    assert c.register(record())
    assert c.register(record())
    assert c.health()["records"] == 1
    with pytest.raises(ValueError):
        c.register(record(tokens=tuple(range(256))))


def test_record_and_per_content_bounds_release_reverse_page_metadata():
    c = catalog(max_records=2, max_sources_per_digest=1)
    first, second = record("a"), record("b", slot=16)
    c.register(first)
    c.register(second)
    assert c.get("a") is None
    assert c.health()["records"] == 1
    assert c.invalidate_page(first.pages[0]) == 0
    third = record("c", tokens=tuple(range(256)), slot=32)
    fourth = record("d", tokens=tuple(range(256, 512)), slot=48)
    c.register(third)
    c.register(fourth)
    assert c.get("b") is None
    assert c.health()["records"] == 2
    assert c.health()["page_keys"] == 32


def test_generation_qualified_invalidation_does_not_remove_new_slot_owner():
    c = catalog()
    r = record()
    c.register(r)
    assert c.invalidate_page(replace(r.pages[0], generation=2)) == 0
    assert c.get(r.record_id) == r
    assert c.invalidate_page(r.pages[0]) == 1
    assert c.lookup_candidates(TOKENS, DOMAIN) == ()
    assert c.health()["page_keys"] == 0
    assert c.invalidate_page(r.pages[0]) == 0


def test_clear_removes_all_hints_and_reverse_references():
    c = catalog()
    c.register(record())
    c.clear()
    assert c.get("source") is None
    assert c.health()["records"] == c.health()["contents"] == c.health()["page_keys"] == 0


def test_query_candidate_count_and_time_budget_are_bounded():
    c = catalog(max_candidates=1)
    c.register(record())
    assert c.lookup_candidates(TOKENS * 3, DOMAIN) == (FragmentMatch("source", 0, 0),)
    assert c.health()["query_truncations"] == 1
    ticks = iter((0.0, 1.0, 2.0, 3.0))
    timed = FragmentCatalog(FragmentIndexConfig(enabled=True), clock=lambda: next(ticks))
    timed.register(record())
    assert timed.lookup_candidates(TOKENS, DOMAIN) == ()
    assert timed.health()["query_truncations"] == 1


@pytest.mark.parametrize("tokens,prefix,node", [
    ((True,) * 256, 0, None), (TOKENS, 1, None), (TOKENS, 272, None),
    (TOKENS, 0, True), (TOKENS * 33, 0, None),
])
def test_query_rejects_malformed_or_over_budget_inputs(tokens, prefix, node):
    with pytest.raises(ValueError):
        catalog().lookup_candidates(tokens, DOMAIN, exact_prefix_length=prefix,
                                    preferred_numa_id=node)
