"""CPU tests of the P1 layer controller; these are not FlashInfer GPU tests."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import minisgl.core as core
from minisgl.core import Batch, Context, Req, SamplingParams
from minisgl.recompute.config import RecomputeConfig
from minisgl.recompute.executor import (
    SelectiveRecomputeExecutor,
    bind_stage_context,
    make_stage_batch,
    select_positions_from_scores,
)
from minisgl.recompute.reference import (
    build_plan,
    causal_attention,
    full_prefill,
    make_reference_model,
)
from minisgl.recompute.types import LayerKV, RequestCachePolicy


def rms(x):
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class Norm:
    def forward_inplace(self, x):
        x.copy_(rms(x))


class FusedNorm:
    def forward(self, x, residual=None):
        if residual is None:
            return rms(x), x
        # Match Qwen's fused add semantics, including its mutable residual.
        residual.add_(x)
        x.copy_(rms(residual))
        return x, residual


class Projection:
    def __init__(self, weight):
        self.weight = weight

    def forward(self, x):
        return x @ self.weight


class Rotary:
    def forward(self, positions, query, key):
        def rotate(x):
            heads = x.reshape(len(positions), -1, 4)
            freq = torch.tensor([1.0, 0.01], dtype=x.dtype)
            angles = positions[:, None].to(x.dtype) * freq
            c, s = angles.cos()[:, None], angles.sin()[:, None]
            left, right = heads.chunk(2, dim=-1)
            return torch.cat((left * c - right * s, right * c + left * s), -1).reshape_as(x)

        return rotate(query), rotate(key)


class TinyAttention:
    def __init__(self, weights, layer_id):
        self.layer_id = layer_id
        self.num_qo_heads, self.num_kv_heads, self.head_dim = 4, 2, 4
        self.qo_attn_dim, self.kv_attn_dim = 16, 8
        self.q_norm, self.k_norm, self.rotary = Norm(), Norm(), Rotary()

    def forward(self, qkv):
        ctx = core.get_global_ctx()
        q, k, v = qkv.split((16, 8, 8), dim=-1)
        self.q_norm.forward_inplace(q.view(-1, 4, 4))
        self.k_norm.forward_inplace(k.view(-1, 2, 4))
        q, k = self.rotary.forward(ctx.batch.positions, q, k)
        out = ctx.attn_backend.forward(q.view(-1, 4, 4), k, v, self.layer_id, ctx.batch)
        return out.reshape(-1, 16)


class MLP:
    def __init__(self, weights):
        self.weights = weights
        self.rows = []

    def forward(self, x):
        self.rows.append(len(x))
        w = self.weights
        return (F.silu(x @ w.gate) * (x @ w.up)) @ w.down


class Decoder:
    def __init__(self, weights, layer_id):
        self.self_attn = SimpleNamespace(
            qkv_proj=Projection(torch.cat((weights.query, weights.key, weights.value), dim=-1)),
            attn=TinyAttention(weights, layer_id),
            o_proj=Projection(weights.output),
        )
        self.mlp = MLP(weights)
        self.input_layernorm, self.post_attention_layernorm = FusedNorm(), FusedNorm()

    def forward(self, x, residual=None):
        x, residual = self.input_layernorm.forward(x, residual)
        a = self.self_attn
        x = a.o_proj.forward(a.attn.forward(a.qkv_proj.forward(x)))
        x, residual = self.post_attention_layernorm.forward(x, residual)
        return self.mlp.forward(x), residual


class Embedding:
    def __init__(self, weight):
        self.weight = weight

    def forward(self, ids):
        return self.weight[ids].clone()


class Head:
    def __init__(self, weight):
        self.weight = weight

    def forward(self, hidden):
        batch = core.get_global_ctx().batch
        rows = batch.attn_metadata.get_last_indices(batch.size)
        return hidden[rows] @ self.weight


class TinyModel:
    def __init__(self, reference):
        self.model = SimpleNamespace(
            embed_tokens=Embedding(reference.embedding),
            layers=SimpleNamespace(op_list=[Decoder(w, i) for i, w in enumerate(reference.layers)]),
            norm=FusedNorm(),
        )
        self.lm_head = Head(reference.lm_head)

    def forward(self):
        x = self.model.embed_tokens.forward(core.get_global_ctx().batch.input_ids)
        residual = None
        for layer in self.model.layers.op_list:
            x, residual = layer.forward(x, residual)
        return self.lm_head.forward(self.model.norm.forward(x, residual)[0])


class Pool:
    def __init__(self, length, layers):
        self.keys = [torch.zeros(length, 1, 2, 4, dtype=torch.float64) for _ in range(layers)]
        self.values = [torch.zeros_like(k) for k in self.keys]
        self.device, self.dtype, self.num_layers = torch.device("cpu"), torch.float64, layers
        self.writes = []

    def k_cache(self, index):
        return self.keys[index]

    def v_cache(self, index):
        return self.values[index]

    def store_kv(self, k, v, out_loc, layer_id):
        self.writes.append((layer_id, tuple(out_loc.tolist())))
        self.keys[layer_id].view(-1, 2, 4).index_copy_(0, out_loc.long(), k.reshape(-1, 2, 4))
        self.values[layer_id].view(-1, 2, 4).index_copy_(0, out_loc.long(), v.reshape(-1, 2, 4))


class Metadata:
    def __init__(self, positions, full_indices):
        self.positions, self.full_indices = positions, full_indices

    def get_last_indices(self, bs):
        assert bs == 1
        return torch.tensor([len(self.positions) - 1], dtype=torch.int64)


class Backend:
    def __init__(self, ctx, config):
        self.ctx = ctx
        self.prepares, self.runs = [], []
        self.synchronizations = 0
        self.failure = None
        self.drain_failure = None

    def prepare(self, batch, *, context_length, full_indices, sparse):
        self.prepares.append((batch.positions.clone(), sparse))
        batch.attn_metadata = Metadata(batch.positions, full_indices)
        return batch.attn_metadata

    def prepare_metadata(self, batch):
        context_length = batch.reqs[0].device_len
        return self.prepare(
            batch, context_length=context_length,
            full_indices=self.ctx.page_table[0, :context_length], sparse=False,
        )

    def forward(self, q, k, v, layer_id, batch):
        self.ctx.kv_cache.store_kv(k, v, batch.out_loc, layer_id)
        return self.run(q, layer_id, batch)

    def run(self, q, layer_id, batch):
        if self.failure is not None and layer_id == 2:
            raise self.failure
        self.runs.append((layer_id, batch.positions.clone(), id(batch.attn_metadata)))
        indices = batch.attn_metadata.full_indices.long()
        key = self.ctx.kv_cache.k_cache(layer_id).view(-1, 2, 4)[indices]
        value = self.ctx.kv_cache.v_cache(layer_id).view(-1, 2, 4)[indices]
        return causal_attention(q, key, value, batch.positions)

    def synchronize(self):
        self.synchronizations += 1
        if self.drain_failure is not None:
            raise self.drain_failure


@pytest.fixture
def fixture(monkeypatch):
    reference = make_reference_model(seed=53, num_layers=4)
    model = TinyModel(reference)
    n = 48
    ids = torch.arange(n).remainder(64)
    # Nontrivial token-slot permutation detects accidental logical/physical mixing.
    slots = torch.roll(torch.arange(n), 7)
    ctx = Context(page_size=16)
    ctx.kv_cache = Pool(n, reference.num_layers)
    ctx.page_table = slots.to(torch.int32)[None]
    config = SimpleNamespace(
        num_layers=reference.num_layers, num_qo_heads=4, num_kv_heads=2,
        head_dim=4, hidden_size=16, vocab_size=64, model_type="qwen3", is_moe=False,
    )
    ctx.attn_backend = Backend(ctx, config)
    req = Req(ids, 0, 0, 1, 9, SamplingParams(), None)
    batch = Batch([req], "prefill")
    batch.input_ids, batch.positions, batch.out_loc = ids.clone(), torch.arange(n), slots
    batch.padded_reqs = [req]
    sentinel_metadata = object()
    batch.attn_metadata = sentinel_metadata
    ctx._batch = batch
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    backends = []

    def backend_factory(ctx, model_config):
        backend = Backend(ctx, model_config)
        backends.append(backend)
        return backend

    executor = SelectiveRecomputeExecutor(model, ctx, config, backend_factory=backend_factory)
    return SimpleNamespace(
        reference=reference, model=model, ctx=ctx, config=config, batch=batch,
        executor=executor, backends=backends, metadata=sentinel_metadata,
    )


def restore_material(f, material):
    slots = f.batch.out_loc.long()
    for i, kv in enumerate(material):
        f.ctx.kv_cache.keys[i].view(-1, 2, 4)[slots] = kv.key
        f.ctx.kv_cache.values[i].view(-1, 2, 4)[slots] = kv.value


def plan_for(f, ratio=0.25):
    return build_plan(
        48, [(16, 32)], RecomputeConfig(enabled=True, ratio=ratio, min_hit_tokens=16),
        num_layers=f.reference.num_layers,
    )


def suffix_batch(f, cached_len=47):
    req = Req(f.batch.input_ids.clone(), 0, cached_len, 1, 10, SamplingParams(), None)
    suffix = Batch([req], "prefill")
    suffix.padded_reqs = [req]
    suffix.input_ids = f.batch.input_ids[cached_len:].clone()
    suffix.positions = torch.arange(cached_len, len(f.batch.input_ids))
    suffix.out_loc = f.batch.out_loc[cached_len:].clone()
    return suffix


def assert_unchanged_context(f, original):
    assert core.get_global_ctx() is f.ctx
    assert f.ctx._batch is f.batch
    assert f.batch.attn_metadata is f.metadata
    assert f.batch.positions is original[0]
    assert f.batch.out_loc is original[1]
    assert f.batch.input_ids is original[2]
    assert f.batch.reqs[0].cached_len == 0
    assert f.batch.reqs[0].device_len == 48


def test_full_forward_matches_independent_cpu_oracle_and_preserves_batch(fixture):
    f = fixture
    original = f.batch.positions, f.batch.out_loc, f.batch.input_ids
    result = f.executor.full_forward(f.batch, capture_kv=True)
    expected = full_prefill(f.reference, f.batch.input_ids)
    torch.testing.assert_close(result.logits[0], expected.logits, rtol=1e-10, atol=1e-10)
    for got, want in zip(result.layer_kv, expected.kv):
        torch.testing.assert_close(got.key, want.key, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(got.value, want.value, rtol=1e-10, atol=1e-10)
    assert result.cache_policy is RequestCachePolicy.EXACT
    assert_unchanged_context(f, original)


def test_all_selected_replaces_wrong_material_with_accurate_layer_kv(fixture):
    f = fixture
    material = full_prefill(f.reference, (f.batch.input_ids + 7) % 64).kv
    before = tuple(LayerKV(x.key.clone(), x.value.clone()) for x in material)
    restore_material(f, material)
    result = f.executor.forward(f.batch, plan_for(f, 1.0), capture_kv=True)
    expected = full_prefill(f.reference, f.batch.input_ids)
    assert result.selected_positions.tolist() == list(range(48))
    assert result.cache_policy is RequestCachePolicy.REQUEST_ONLY
    for got, want in zip(result.layer_kv, expected.kv):
        torch.testing.assert_close(got.key, want.key, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(got.value, want.value, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(result.logits[0], expected.logits, rtol=1e-10, atol=1e-10)
    for source, snapshot in zip(material, before):
        assert torch.equal(source.key, snapshot.key)
        assert torch.equal(source.value, snapshot.value)


def test_teacher_forcing_suffix_reads_full_context_without_advancing_request(fixture):
    f = fixture
    expected = full_prefill(f.reference, f.batch.input_ids)
    restore_material(f, expected.kv)
    # The teacher-forced suffix has one Query but must attend to all 48 KV rows.
    suffix = suffix_batch(f)
    req = suffix.reqs[0]
    for key, value in zip(f.ctx.kv_cache.keys, f.ctx.kv_cache.values):
        key.view(-1, 2, 4)[suffix.out_loc.long()] = 0
        value.view(-1, 2, 4)[suffix.out_loc.long()] = 0
    result = f.executor.full_forward(suffix, capture_kv=True)
    torch.testing.assert_close(result.logits[0], expected.logits, rtol=1e-10, atol=1e-10)
    for got, want in zip(result.layer_kv, expected.kv):
        torch.testing.assert_close(got.key, want.key, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(got.value, want.value, rtol=1e-10, atol=1e-10)
    assert req.cached_len == 47
    assert req.device_len == 48
    assert core.get_global_ctx() is f.ctx
    assert f.ctx.batch is f.batch


def test_suffix_keeps_request_only_policy_after_selective_prompt(fixture):
    f = fixture
    restore_material(f, full_prefill(f.reference, (f.batch.input_ids + 7) % 64).kv)
    fused = f.executor.forward(f.batch, plan_for(f))
    assert fused.cache_policy is RequestCachePolicy.REQUEST_ONLY
    suffix = f.executor.full_forward(suffix_batch(f))
    assert suffix.cache_policy is RequestCachePolicy.REQUEST_ONLY
    # A complete accurate Prompt replaces the approximate state. Certifying
    # subsequently restored external prefixes is outside the P1 contract.
    accurate = f.executor.full_forward(f.batch)
    assert accurate.cache_policy is RequestCachePolicy.EXACT


def test_disabled_fallback_rebuilds_complete_exact_state(fixture):
    f = fixture
    restore_material(f, full_prefill(f.reference, (f.batch.input_ids + 9) % 64).kv)
    f.executor.forward(f.batch, plan_for(f))
    fallback = f.executor.forward(
        f.batch, replace(plan_for(f), enabled=False, fallback_reason="disabled")
    )
    assert fallback.cache_policy is RequestCachePolicy.EXACT
    assert fallback.diagnostics["fallback_reason"] == "disabled"
    exact = full_prefill(f.reference, f.batch.input_ids)
    torch.testing.assert_close(fallback.logits[0], exact.logits, rtol=1e-10, atol=1e-10)


def test_check_layer_scores_before_full_store_then_crops_query_and_residual(fixture):
    f = fixture
    material = tuple(
        LayerKV(kv.key.clone(), kv.value.clone())
        for kv in full_prefill(f.reference, f.batch.input_ids).kv
    )
    material[1].key[30].add_(100)
    restore_material(f, material)
    original = f.batch.positions, f.batch.out_loc, f.batch.input_ids
    result = f.executor.forward(f.batch, plan_for(f, 1 / 16), capture_kv=True)
    selected = [*range(16), 30, *range(32, 48)]
    assert result.selected_positions.tolist() == selected
    exact = full_prefill(f.reference, f.batch.input_ids)
    for got, want in zip(result.layer_kv[:2], exact.kv[:2]):
        torch.testing.assert_close(got.key, want.key, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(got.value, want.value, rtol=1e-10, atol=1e-10)
    writes = f.ctx.kv_cache.writes
    assert writes[0][1] == tuple(f.batch.out_loc.tolist())
    assert writes[1][1] == tuple(f.batch.out_loc.tolist())
    assert writes[2][1] == tuple(f.batch.out_loc[selected].tolist())
    assert writes[3][1] == writes[2][1]
    assert [layer.mlp.rows for layer in f.model.model.layers.op_list] == [[48], [33], [33], [33]]
    backend = f.backends[0]
    assert len(backend.prepares) == 2
    assert backend.prepares[0][1] is False
    assert backend.prepares[1][1] is True
    assert [p.tolist() for _, p, _ in backend.runs] == [
        list(range(48)), selected, selected, selected,
    ]
    assert len({metadata_id for _, _, metadata_id in backend.runs[1:]}) == 1
    assert_unchanged_context(f, original)


@pytest.mark.parametrize("failure", [RuntimeError("layer failed"), KeyboardInterrupt()])
def test_failed_or_cancelled_forward_drains_and_restores_context(fixture, failure):
    f = fixture
    restore_material(f, full_prefill(f.reference, f.batch.input_ids).kv)
    f.backends[0].failure = failure
    original = f.batch.positions, f.batch.out_loc, f.batch.input_ids
    with pytest.raises(type(failure)):
        f.executor.forward(f.batch, plan_for(f))
    assert f.backends[0].synchronizations >= 1
    assert_unchanged_context(f, original)


def test_failed_drain_retains_work_and_blocks_reuse_until_successful_sync(fixture):
    f = fixture
    restore_material(f, full_prefill(f.reference, f.batch.input_ids).kv)
    backend = f.backends[0]
    backend.failure = RuntimeError("layer failed")
    backend.drain_failure = RuntimeError("GPU drain failed")
    original = f.batch.positions, f.batch.out_loc, f.batch.input_ids
    with pytest.raises(RuntimeError, match="layer failed"):
        f.executor.forward(f.batch, plan_for(f))
    assert f.executor._inflight
    assert_unchanged_context(f, original)
    backend.failure = None
    writes_before_retry = len(f.ctx.kv_cache.writes)
    with pytest.raises(RuntimeError, match="GPU drain failed"):
        f.executor.full_forward(f.batch)
    assert len(f.ctx.kv_cache.writes) == writes_before_retry
    assert f.executor._inflight
    backend.drain_failure = None
    f.executor.synchronize()
    assert not f.executor._inflight
    assert f.executor.full_forward(f.batch).cache_policy is RequestCachePolicy.EXACT
    assert_unchanged_context(f, original)


def test_stage_binding_restores_nested_context_even_on_base_exception(fixture):
    f = fixture
    selected = torch.tensor([1, 7, 47])
    stage = make_stage_batch(f.batch, selected, f.batch.out_loc[selected])
    with pytest.raises(KeyboardInterrupt):
        with bind_stage_context(f.ctx, stage):
            assert core.get_global_ctx() is not f.ctx
            assert core.get_global_ctx().batch is stage
            assert f.ctx.batch is f.batch
            raise KeyboardInterrupt
    assert core.get_global_ctx() is f.ctx
    assert f.ctx.batch is f.batch
    assert f.batch.attn_metadata is f.metadata


def test_selection_is_stable_and_never_discards_mandatory_rows(fixture):
    f = fixture
    plan = plan_for(f)
    scores = torch.zeros(len(plan.optional_positions))
    selected = select_positions_from_scores(plan, scores)
    assert selected.tolist() == [*range(20), *range(32, 48)]
    scores[-1] = 100
    selected = select_positions_from_scores(plan, scores)
    assert selected.tolist() == [*range(19), 31, *range(32, 48)]


def test_prefix_plan_is_rejected_before_any_write(fixture):
    f = fixture
    with pytest.raises((ValueError, NotImplementedError)):
        f.executor.forward(f.batch, replace(plan_for(f), exact_prefix_length=16))
    assert f.ctx.kv_cache.writes == []
    assert f.ctx.batch is f.batch


def test_reordered_original_positions_are_rejected_before_store(fixture):
    f = fixture
    f.batch.positions = f.batch.positions.flip(0)
    with pytest.raises(ValueError):
        f.executor.forward(f.batch, plan_for(f))
    assert f.ctx.kv_cache.writes == []


def test_nonfinite_check_scores_are_rejected(fixture):
    plan = plan_for(fixture)
    scores = torch.zeros(len(plan.optional_positions))
    scores[3] = float("nan")
    with pytest.raises(ValueError):
        select_positions_from_scores(plan, scores)
