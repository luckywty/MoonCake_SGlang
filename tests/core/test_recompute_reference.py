"""P0 contracts for CPU selective recompute; no CUDA or production context mutation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest
import torch

import minisgl.core as core
from minisgl.recompute.config import RecomputeConfig
from minisgl.recompute.reference import (
    build_plan,
    causal_attention,
    full_prefill,
    make_reference_model,
    select_positions,
    selective_prefill,
)
from minisgl.recompute.types import LayerKV, RequestCachePolicy


@pytest.fixture
def model():
    return make_reference_model(seed=17)


@pytest.fixture
def config():
    # A small page-sized fixture tests the algorithm, not the future 256-token index.
    return RecomputeConfig(enabled=True, ratio=0.25, min_hit_tokens=16)


def token_ids(length=48):
    return torch.arange(length, dtype=torch.int64).remainder(64)


def assert_kv_close(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a.key, b.key, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(a.value, b.value, rtol=1e-10, atol=1e-10)


def clone_kv(kv):
    return tuple(LayerKV(key=layer.key.clone(), value=layer.value.clone()) for layer in kv)


def test_configuration_defaults_are_disabled_and_immutable():
    config = RecomputeConfig()
    assert config.enabled is False
    assert config.check_layer == 1
    assert config.page_size == 16
    assert config.fragment_tokens == 256
    with pytest.raises(FrozenInstanceError):
        config.enabled = True


@pytest.mark.parametrize(
    "changes",
    [
        {"ratio": 0.0},
        {"ratio": -0.1},
        {"ratio": 1.01},
        {"ratio": float("nan")},
        {"ratio": float("inf")},
        {"check_layer": 0},
        {"check_layer": -1},
        {"page_size": 8},
        {"fragment_tokens": 0},
        {"fragment_tokens": 17},
        {"min_hit_tokens": -1},
        {"max_prompt_tokens": 0},
    ],
)
def test_invalid_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        RecomputeConfig(**changes)


def test_full_reference_is_deterministic_and_has_no_cache_dependency(model):
    ids = token_ids()
    first = full_prefill(model, ids)
    second = full_prefill(make_reference_model(seed=17), ids)
    assert_kv_close(first.kv, second.kv)
    torch.testing.assert_close(first.logits, second.logits, rtol=0, atol=0)
    assert first.cache_policy is RequestCachePolicy.EXACT
    assert first.selected_positions == tuple(range(len(ids)))
    assert first.logits.shape == (64,)


@pytest.mark.parametrize("exact_prefix_length", [0, 16])
def test_all_selected_matches_full_prefill_layer_kv_and_logits(model, config, exact_prefix_length):
    ids = token_ids()
    exact = full_prefill(model, ids)
    source_ids = ids.clone()
    # Keep the exact prefix unchanged; the loaded body is from another context.
    source_ids[exact_prefix_length:32] = (source_ids[exact_prefix_length:32] + 5) % 64
    material = full_prefill(model, source_ids).kv
    result = selective_prefill(
        model,
        ids,
        material,
        [(16, 32)],
        replace(config, ratio=1.0),
        exact_prefix_length=exact_prefix_length,
    )
    assert result.plan.enabled
    assert result.cache_policy is RequestCachePolicy.REQUEST_ONLY
    assert result.selected_positions == tuple(range(exact_prefix_length, len(ids)))
    assert_kv_close(result.kv, exact.kv)
    torch.testing.assert_close(result.logits, exact.logits, rtol=1e-10, atol=1e-10)


def test_check_layer_writes_all_kv_but_only_selected_queries(model, config):
    ids = token_ids()
    source_ids = (ids + 3) % 64
    material = full_prefill(model, source_ids).kv
    before = clone_kv(material)
    result = selective_prefill(model, ids, material, [(16, 32)], config)
    exact = full_prefill(model, ids)
    selected = result.selected_positions
    all_positions = tuple(range(len(ids)))
    assert len(selected) < len(ids)
    assert result.query_positions_by_layer[0] == all_positions
    assert result.query_positions_by_layer[1] == selected
    assert result.kv_write_positions_by_layer[0] == all_positions
    assert result.kv_write_positions_by_layer[1] == all_positions
    assert result.query_positions_by_layer[2] == selected
    assert result.kv_write_positions_by_layer[2] == selected
    # Layer 1 KV is exact although its Attention/MLP handles fewer rows.
    assert_kv_close(result.kv[:2], exact.kv[:2])
    unselected = sorted(set(range(len(ids))) - set(selected))
    assert unselected
    torch.testing.assert_close(result.kv[2].key[unselected], material[2].key[unselected])
    torch.testing.assert_close(result.kv[2].value[unselected], material[2].value[unselected])
    # All check-layer KV is fresh, so its selected Attention/MLP rows are
    # exact; those rows' NEXT-layer K and V must both match accurate prefill.
    torch.testing.assert_close(result.kv[2].key[list(selected)], exact.kv[2].key[list(selected)])
    torch.testing.assert_close(
        result.kv[2].value[list(selected)], exact.kv[2].value[list(selected)]
    )
    # Both the original tensors and bytes remain unchanged after successful fusion.
    for i, (layer, snapshot) in enumerate(zip(material, before)):
        assert torch.equal(layer.key, snapshot.key)
        assert torch.equal(layer.value, snapshot.value)
        assert layer.key.data_ptr() != result.kv[i].key.data_ptr()
        assert layer.value.data_ptr() != result.kv[i].value.data_ptr()


def test_check_layer_scores_loaded_k_before_full_kv_overwrite(model, config):
    ids = token_ids()
    material = clone_kv(full_prefill(model, ids).kv)
    material[1].key[30] += 100.0
    snapshot = material[1].key.clone()
    result = selective_prefill(
        model, ids, material, [(16, 32)], replace(config, ratio=1 / 16)
    )
    # All other optional positions have zero deviation. If the check-layer
    # store happened first, every score would tie and position 16 would win.
    assert result.selected_positions == (*range(16), 30, *range(32, 48))
    assert torch.equal(material[1].key, snapshot)


def test_model_factory_does_not_change_global_rng():
    state = torch.random.get_rng_state()
    try:
        make_reference_model(seed=991)
        assert torch.equal(torch.random.get_rng_state(), state)
    finally:
        torch.random.set_rng_state(state)


def test_reference_stays_on_cpu_under_an_ambient_meta_device(model, config):
    ids = token_ids()
    material = full_prefill(model, (ids + 3) % 64).kv
    expected_full = full_prefill(model, ids)
    expected_fused = selective_prefill(model, ids, material, [(16, 32)], config)

    # Offline reference execution must not inherit a serving caller's device
    # context when creating weights, indices, masks, or intermediate metadata.
    with torch.device("meta"):
        created = make_reference_model(seed=17)
        created_full = full_prefill(created, ids)
        actual_full = full_prefill(model, ids)
        actual_fused = selective_prefill(model, ids, material, [(16, 32)], config)

    assert created.embedding.device.type == "cpu"
    assert created.lm_head.device.type == "cpu"
    for actual, expected in (
        (created_full, expected_full),
        (actual_full, expected_full),
        (actual_fused, expected_fused),
    ):
        assert actual.logits.device.type == "cpu"
        assert all(layer.key.device.type == "cpu" for layer in actual.kv)
        assert all(layer.value.device.type == "cpu" for layer in actual.kv)
        assert_kv_close(actual.kv, expected.kv)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        assert actual.selected_positions == expected.selected_positions


def test_exact_prefix_is_not_rewritten_or_included_in_optional_budget(model, config):
    ids = token_ids()
    material = full_prefill(model, ids).kv
    result = selective_prefill(
        model, ids, material, [(16, 32)], config, exact_prefix_length=16
    )
    assert set(result.selected_positions).isdisjoint(range(16))
    for positions in result.kv_write_positions_by_layer:
        assert set(positions).isdisjoint(range(16))
    for actual, source in zip(result.kv, material):
        assert torch.equal(actual.key[:16], source.key[:16])
        assert torch.equal(actual.value[:16], source.value[:16])


def test_misses_are_mandatory_and_ties_break_by_original_position(config):
    plan = build_plan(48, [(16, 32)], config, num_layers=3)
    assert plan.mandatory_positions == (*range(16), *range(32, 48))
    assert plan.optional_positions == tuple(range(16, 32))
    chosen = select_positions(plan, torch.zeros(48, dtype=torch.float64))
    assert chosen == (*range(20), *range(32, 48))
    assert set(plan.mandatory_positions).issubset(chosen)
    assert select_positions(plan, torch.zeros(48, dtype=torch.float64)) == chosen


def test_last_prompt_token_is_mandatory_even_when_material_covers_it(config):
    plan = build_plan(32, [(0, 32)], config, num_layers=3)
    assert plan.mandatory_positions == (31,)
    assert 31 not in plan.optional_positions
    scores = torch.arange(32, dtype=torch.float64)
    scores[31] = -1e6
    chosen = select_positions(plan, scores)
    assert 31 in chosen
    assert len(chosen) == 1 + int(31 * config.ratio)
    assert chosen == tuple(sorted(chosen))


def test_tiny_ratio_still_selects_one_optional_position(config):
    plan = build_plan(32, [(0, 32)], replace(config, ratio=1e-12), num_layers=3)
    chosen = select_positions(plan, torch.zeros(32, dtype=torch.float64))
    assert chosen == (0, 31)


def test_empty_optional_set_keeps_all_mandatory_positions(config):
    plan = build_plan(32, [(0, 32)], config, num_layers=3)
    # A plan may force all covered rows, leaving no proportional budget.
    mandatory = tuple(range(32))
    plan = replace(plan, mandatory_positions=mandatory, optional_positions=())
    assert select_positions(plan, torch.zeros(32, dtype=torch.float64)) == mandatory


def test_single_token_fallback_preserves_last_row_and_logits(model, config):
    ids = [7]
    actual = selective_prefill(model, ids, None, [], config)
    expected = full_prefill(model, ids)
    assert actual.plan.fallback_reason == "insufficient_hits"
    assert actual.selected_positions == (0,)
    assert all(positions == (0,) for positions in actual.query_positions_by_layer)
    assert_kv_close(actual.kv, expected.kv)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)


def test_noncontiguous_causal_attention_matches_analytic_prefix_mean():
    # With zero keys, each legal prefix is uniformly weighted. GQA heads 0/1
    # read KV head 0, and query heads 2/3 read KV head 1.
    positions = torch.tensor([0, 3, 8, 11], dtype=torch.int64)
    q = torch.ones(4, 4, 2, dtype=torch.float64)
    k = torch.zeros(12, 2, 2, dtype=torch.float64)
    v = torch.empty_like(k)
    rows = torch.arange(12, dtype=torch.float64)
    v[:, 0, 0] = rows
    v[:, 0, 1] = rows + 0.5
    v[:, 1] = v[:, 0] + 100
    result = causal_attention(q, k, v, positions)
    expected = torch.empty_like(result)
    for i, p in enumerate(positions.tolist()):
        expected[i, :2] = torch.tensor([p / 2, p / 2 + 0.5], dtype=torch.float64)
        expected[i, 2:] = expected[i, :2] + 100
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)


def test_future_kv_cannot_influence_an_earlier_sparse_query():
    generator = torch.Generator().manual_seed(9)
    q = torch.randn(3, 4, 4, dtype=torch.float64, generator=generator)
    k = torch.randn(16, 2, 4, dtype=torch.float64, generator=generator)
    v = torch.randn(16, 2, 4, dtype=torch.float64, generator=generator)
    positions = torch.tensor([1, 7, 15], dtype=torch.int64)
    before = causal_attention(q, k, v, positions)
    changed_k, changed_v = k.clone(), v.clone()
    changed_k[2:] += 1000
    changed_v[2:] -= 1000
    after = causal_attention(q, changed_k, changed_v, positions)
    torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
    assert not torch.allclose(before[-1], after[-1])


@pytest.mark.parametrize(
    ("length", "ranges", "changes", "reason"),
    [
        (48, [(16, 32)], {"enabled": False}, "disabled"),
        (48, [], {}, "insufficient_hits"),
        (48, [(16, 32)], {"min_hit_tokens": 32}, "insufficient_hits"),
        (48, [(16, 32)], {"max_prompt_tokens": 32}, "prompt_too_long"),
        (48, [(16, 32)], {"check_layer": 3}, "unsupported_check_layer"),
        (48, [(1, 17)], {}, "unaligned_match"),
        (48, [(15, 31)], {}, "unaligned_match"),
        (48, [(17, 33)], {}, "unaligned_match"),
        (48, [(16, 31)], {}, "unaligned_match"),
    ],
)
def test_plan_fallback_conditions(config, length, ranges, changes, reason):
    plan = build_plan(length, ranges, replace(config, **changes), num_layers=3)
    assert not plan.enabled
    assert plan.fallback_reason == reason


@pytest.mark.parametrize("ranges", [[(-16, 16)], [(16, 64)], [(32, 16)]])
def test_out_of_bounds_or_reversed_ranges_are_invalid(config, ranges):
    with pytest.raises(ValueError):
        build_plan(48, ranges, config, num_layers=3)


@pytest.mark.parametrize("reason", ["disabled", "missing_cached_kv"])
def test_fallback_executes_a_complete_accurate_prefill(model, config, reason):
    ids = token_ids()
    source = None if reason == "missing_cached_kv" else full_prefill(model, ids).kv
    requested = config if reason == "missing_cached_kv" else RecomputeConfig()
    actual = selective_prefill(model, ids, source, [(16, 32)], requested)
    expected = full_prefill(model, ids)
    assert actual.cache_policy is RequestCachePolicy.EXACT
    assert not actual.plan.enabled
    assert actual.plan.fallback_reason == reason
    assert_kv_close(actual.kv, expected.kv)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)


def test_reference_never_replaces_production_global_context(model, config, monkeypatch):
    sentinel = object()
    monkeypatch.setattr(core, "_GLOBAL_CTX", sentinel)
    ids = token_ids()
    source = full_prefill(model, ids).kv
    selective_prefill(model, ids, source, [(16, 32)], config)
    assert core._GLOBAL_CTX is sentinel
    malformed = (LayerKV(source[0].key[:-1], source[0].value[:-1]), *source[1:])
    with pytest.raises(ValueError):
        selective_prefill(model, ids, malformed, [(16, 32)], config)
    assert core._GLOBAL_CTX is sentinel


def test_invalid_material_shape_is_rejected_without_modification(model, config):
    ids = token_ids()
    source = full_prefill(model, ids).kv
    before = clone_kv(source)
    malformed = (LayerKV(source[0].key, source[0].value[:, :1]), *source[1:])
    with pytest.raises(ValueError):
        selective_prefill(model, ids, malformed, [(16, 32)], config)
    assert_kv_close(source, before)
