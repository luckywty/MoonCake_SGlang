"""Directory provenance binding rejects downgrade before taking reader refs."""

from dataclasses import replace
from uuid import uuid4

import pytest
from test_shared_fragment_directory import (
    SOURCE, directory, handoff_descriptor, registered, reserve,
)


def committed():
    d = directory()
    registered(d)
    plan = reserve(d, SOURCE + (999,))
    token = plan["handoff_pin_token"]
    d.commit_and_pin(token, "p")
    return d, plan, token, handoff_descriptor(d, plan)


def test_request_only_grant_is_not_claimable_through_v1():
    d, plan, token, descriptor = committed()
    before = d.health()["readers"]
    with pytest.raises(ValueError, match="v2"):
        d.claim_handoff(token, "d", descriptor.request.transfer_id, plan["pages"], plan["tail"])
    assert d.health()["readers"] == before
    assert d.claim_handoff_v2(token, "d", descriptor)
    assert d.claim_handoff_v2(token, "d", descriptor.to_object())
    assert d.health()["readers"] == before + 17
    d.read_handoff_done(token, "d")
    assert d.health()["temporary_pages"] == 0
    assert d.health()["fragment_source_reserved_pages"] == 16


@pytest.mark.parametrize("kind", ["downgrade", "kind", "prompt", "model", "pool", "host", "generation"])
def test_descriptor_cannot_change_grant_policy_or_physical_identity(kind):
    d, _, token, descriptor = committed()
    if kind == "downgrade":
        changed = replace(descriptor, cache_policy="EXACT", recompute_policy_version=0,
                          page_kinds=("EXACT_HISTORY",) * len(descriptor.pages))
    elif kind == "kind":
        changed = replace(descriptor, page_kinds=("EXACT_HISTORY",) + descriptor.page_kinds[1:])
    elif kind == "prompt":
        changed = replace(descriptor, request=replace(descriptor.request,
                          prompt_ids=(777,) + descriptor.request.prompt_ids[1:]))
    elif kind == "model":
        changed = replace(descriptor, layout=replace(descriptor.layout, model_fingerprint="b" * 64))
    elif kind == "generation":
        changed = replace(descriptor, pages=(replace(descriptor.pages[0], generation=9),)
                          + descriptor.pages[1:])
    else:
        changed = replace(descriptor, **{"host_id" if kind == "host" else kind: "other"})
    before = d.health()["readers"]
    with pytest.raises(ValueError):
        d.claim_handoff_v2(token, "d", changed)
    assert d.health()["readers"] == before
    assert not d.handoffs[token].readers


def test_capabilities_are_default_off_and_rpc_is_strict():
    d = directory(enabled=False)
    assert d.handoff_rpc("p", {"op": "handoff_capabilities", "seq": 1})["enabled"] is False
    with pytest.raises(ValueError):
        d.handoff_rpc("p", {"op": "handoff_capabilities", "seq": 1, "unknown": True})
    d, _, _, descriptor = committed()
    assert d.handoff_rpc("d", {"op": "handoff_claim_v2", "seq": 1,
                              "descriptor": descriptor.to_object()})
    with pytest.raises(ValueError):
        d.handoff_rpc("d", {"op": "handoff_claim_v2", "seq": 2,
                           "descriptor": descriptor.to_object(), "cache_policy": "EXACT"})


@pytest.mark.parametrize("tail", [0, 5])
@pytest.mark.parametrize("commit", [False, True])
def test_private_accurate_reference_never_reuses_or_publishes_history(tail, commit):
    d = directory()
    source_pages, _ = registered(d)
    history = set(d.entries)
    target = SOURCE + tuple(range(900, 900 + tail))
    plan = d.handoff_rpc("p", {"op": "handoff_begin_private", "seq": 1,
        "transfer_id": str(uuid4()), "tokens": list(target), "preferred_numa_id": 0})
    token = plan["handoff_pin_token"]
    record = d.handoffs[token]
    assert plan["write_indices"] == list(range(16))
    assert record.page_kinds == ("REQUEST_TEMP",) * 16
    assert record.cache_policy == "REQUEST_ONLY" and record.prompt_ids == target
    assert {entry.page for entry in record.pages}.isdisjoint(source_pages)
    assert set(d.entries) == history
    assert d.health()["fragment_source_reserved_pages"] == 0
    assert d.health()["temporary_pages"] == 16 + bool(tail)
    if commit:
        d.commit_and_pin(token, "p")
        d.adopt_handoff(token, "proxy")
        descriptor = handoff_descriptor(d, plan)
        assert d.claim_handoff_v2(token, "d", descriptor)
        d.release_handoff(token, "proxy")
        assert d.health()["temporary_pages"] == 16 + bool(tail)
        d.read_handoff_done(token, "d")
    else:
        d.release_handoff(token, "p")
    assert set(d.entries) == history
    assert d.health()["temporary_pages"] == d.health()["handoff_reserved_pages"] == 0
    assert d.health()["staged_pages"] == d.health()["readers"] == 0
    assert not d.handoffs


def test_private_accurate_reference_requires_capabilities_and_strict_rpc():
    with pytest.raises(ValueError, match="v2"):
        directory(enabled=False).begin_private_handoff(str(uuid4()), SOURCE, 0, "p")
    d = directory()
    with pytest.raises(ValueError, match="fields"):
        d.handoff_rpc("p", {"op": "handoff_begin_private", "seq": 1,
            "transfer_id": str(uuid4()), "tokens": list(SOURCE), "preferred_numa_id": 0,
            "reuse_prefix": True})
    assert not d.handoffs
