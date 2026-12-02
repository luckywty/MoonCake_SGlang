"""Strict v2 identities and explicit negotiation preserve legacy v1 parsing."""

from dataclasses import replace
from uuid import uuid4

import pytest
from minisgl.disagg.control import StartRequest
from minisgl.disagg.pool_handoff_protocol import (
    HandoffCapabilities, HandoffDescriptor, HandoffDescriptorV2,
    parse_handoff_descriptor, require_recompute_capabilities,
)
from minisgl.disagg.protocol import KVLayout
from minisgl.disagg.shared_dram_pool import SharedPage


def descriptor(tokens=32, **kwargs):
    page_count, tail_tokens = divmod(tokens, 16)
    return HandoffDescriptorV2(
        StartRequest(str(uuid4()), 0, tuple(range(tokens)), 4, True),
        KVLayout("a" * 64, "bfloat16", 2, 1, 4, 16), 3, None,
        tuple(SharedPage(f"{i+1:064x}", 0, i, 1) for i in range(page_count)),
        SharedPage("f" * 64, 0, page_count, 1) if tail_tokens else None,
        tail_tokens, "a" * 32, "host", "pool", "b" * 64, {},
        page_kinds=("REQUEST_TEMP",) * page_count, **kwargs,
    )


def test_v2_round_trip_and_version_dispatch_leave_v1_strict():
    v2 = descriptor(33)
    assert parse_handoff_descriptor(v2.to_object()) == v2
    v1 = HandoffDescriptor(**{
        key: value for key, value in v2.__dict__.items()
        if key in HandoffDescriptor.__dataclass_fields__ and key != "version"
    })
    assert parse_handoff_descriptor(v1.to_object()) == v1
    with pytest.raises(ValueError):
        HandoffDescriptor.from_object(v2.to_object())
    for change in ({"version": True}, {"version": 3}, {"unknown": 1}):
        with pytest.raises(ValueError):
            parse_handoff_descriptor({**v2.to_object(), **change})


@pytest.mark.parametrize("change", [
    {"cache_policy": "APPROX"}, {"page_kinds": ("REQUEST_TEMP",)},
    {"page_kinds": ("REQUEST_TEMP", "EXACT_HISTORY")},
    {"page_kinds": ("EXACT_HISTORY", "EXACT_HISTORY")},
    {"recompute_policy_version": True}, {"recompute_policy_version": 2},
    {"cache_policy": "EXACT"},
    {"diagnostics": {"version": 2}}, {"diagnostics": {"version": True}},
    {"diagnostics": {"version": 1, "unknown": 1}},
    {"diagnostics": {"version": 1, "timings": {"copy": float("nan")}}},
    {"diagnostics": {"version": 1, "metrics": {"matched": -1}}},
    {"diagnostics": {"version": 1, "metrics": {"matched": 2**10000}}},
])
def test_invalid_policy_geometry_or_diagnostics_reject_before_claim(change):
    with pytest.raises(ValueError):
        replace(descriptor(), **change)


def test_v2_diagnostics_are_separate_from_original_timing_whitelist():
    v2 = descriptor(diagnostics={"version": 1, "metrics": {"matched_tokens": 256},
                                 "timings": {"source_h2d_ms": 1.0}})
    assert v2.timings == {}
    with pytest.raises(ValueError):
        replace(v2, timings={"source_h2d_ms": 1})


def test_capability_default_off_round_trip_and_all_peers_required():
    legacy, enabled = HandoffCapabilities(), HandoffCapabilities.for_recompute(True)
    assert HandoffCapabilities.from_object(enabled.to_object()) == enabled
    assert require_recompute_capabilities(enabled, enabled.to_object())
    for other in (None, legacy, legacy.to_object()):
        with pytest.raises(ValueError, match="capabilit"):
            require_recompute_capabilities(enabled, other)
    with pytest.raises(ValueError):
        HandoffCapabilities.from_object({**enabled.to_object(), "version": 2})


@pytest.mark.parametrize("change", [
    {"descriptor_versions": [1]}, {"fragment_rpc_versions": []},
    {"page_kinds": ["EXACT_HISTORY"]}, {"cache_policies": ["EXACT"]},
    {"recompute_policy_versions": [2]}, {"diagnostics_versions": []},
])
def test_partial_capability_support_is_not_enough(change):
    data = HandoffCapabilities.for_recompute(True).to_object()
    with pytest.raises(ValueError, match="capabilit"):
        require_recompute_capabilities({**data, **change})
