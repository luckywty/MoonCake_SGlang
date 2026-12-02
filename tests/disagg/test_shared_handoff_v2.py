"""Directory provenance binding rejects downgrade before taking reader refs."""

from dataclasses import replace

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
