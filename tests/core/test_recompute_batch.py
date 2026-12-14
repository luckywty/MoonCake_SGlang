"""Joint small-Qwen CPU forwards protect P4 per-request KV/selection boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import minisgl.core as core
from minisgl.core import Batch, Context, Req, SamplingParams
from minisgl.recompute.config import RecomputeConfig
from minisgl.recompute.executor import SelectiveRecomputeExecutor
from minisgl.recompute.reference import build_plan, causal_attention, full_prefill, make_reference_model
from test_recompute_executor import Backend, Pool, TinyModel


class BatchMetadata:
    def __init__(self, batch, full_indices, context_lengths, query_lengths):
        self.positions = batch.positions
        self.full_indices = full_indices
        self.context_lengths, self.query_lengths = tuple(context_lengths), tuple(query_lengths)

    def get_last_indices(self, bs):
        assert bs == len(self.query_lengths)
        return torch.tensor(self.query_lengths).cumsum(0) - 1


class BatchBackend(Backend):
    def prepare_batch(self, batch, *, context_lengths, full_indices, query_lengths, sparse):
        self.prepares.append((batch.positions.clone(), sparse))
        batch.attn_metadata = BatchMetadata(batch, full_indices, context_lengths, query_lengths)
        return batch.attn_metadata

    def run(self, q, layer_id, batch):
        if not isinstance(batch.attn_metadata, BatchMetadata):
            return super().run(q, layer_id, batch)
        if self.failure is not None and layer_id == 2:
            raise self.failure
        self.runs.append((layer_id, batch.positions.clone(), id(batch.attn_metadata)))
        metadata = batch.attn_metadata
        result, q_start, k_start = [], 0, 0
        for n, rows in zip(metadata.context_lengths, metadata.query_lengths, strict=True):
            slots = metadata.full_indices[k_start:k_start + n].long()
            key = self.ctx.kv_cache.k_cache(layer_id).view(-1, 2, 4)[slots]
            value = self.ctx.kv_cache.v_cache(layer_id).view(-1, 2, 4)[slots]
            result.append(causal_attention(q[q_start:q_start + rows], key, value,
                                           batch.positions[q_start:q_start + rows]))
            q_start += rows
            k_start += n
        return torch.cat(result)


@pytest.fixture
def fixture(monkeypatch):
    reference = make_reference_model(seed=53, num_layers=4)
    lengths = (48, 35)
    total = sum(lengths)
    slots = torch.roll(torch.arange(total), 11)
    ctx = Context(page_size=16)
    ctx.kv_cache = Pool(total, reference.num_layers)
    ctx.page_table = torch.zeros((2, 64), dtype=torch.int32)
    ctx.page_table[0, :lengths[0]] = slots[:lengths[0]]
    ctx.page_table[1, :lengths[1]] = slots[lengths[0]:]
    config = SimpleNamespace(num_layers=4, num_qo_heads=4, num_kv_heads=2,
                             head_dim=4, hidden_size=16, vocab_size=64, model_type="qwen3")
    ctx.attn_backend = BatchBackend(ctx, config)
    ids = (torch.arange(48) % 64, (torch.arange(35) * 3 + 5) % 64)
    reqs = [Req(tokens, i, 0, 1, i, SamplingParams(), None) for i, tokens in enumerate(ids)]
    batch = Batch(reqs, "prefill")
    batch.padded_reqs = reqs.copy()
    batch.input_ids = torch.cat(ids)
    batch.positions = torch.cat([torch.arange(n) for n in lengths])
    batch.out_loc = slots.clone()
    batch.attn_metadata = object()
    ctx._batch = batch
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    model = TinyModel(reference)
    executor = SelectiveRecomputeExecutor(model, ctx, config, backend_factory=BatchBackend)
    material = [full_prefill(reference, (tokens + 7) % 64).kv for tokens in ids]
    return SimpleNamespace(reference=reference, ctx=ctx, config=config, model=model,
                           executor=executor, lengths=lengths, ids=ids, batch=batch, material=material)


def restore(f):
    for row, material in enumerate(f.material):
        slots = f.ctx.page_table[row, :f.lengths[row]].long()
        for layer, kv in enumerate(material):
            f.ctx.kv_cache.keys[layer].view(-1, 2, 4)[slots] = kv.key
            f.ctx.kv_cache.values[layer].view(-1, 2, 4)[slots] = kv.value


def plans(f, ratios=(0.25, 0.5)):
    return tuple(build_plan(n, [(16, 32)], RecomputeConfig(
        enabled=True, ratio=r, min_hit_tokens=16), 4)
                 for n, r in zip(f.lengths, ratios, strict=True))


def single_batch(f, row):
    req = f.batch.reqs[row]
    b = Batch([req], "prefill")
    b.padded_reqs = [req]
    b.input_ids = req.input_ids.clone()
    b.positions = torch.arange(f.lengths[row])
    b.out_loc = f.ctx.page_table[row, :f.lengths[row]].clone()
    return b


@pytest.mark.parametrize("ratios", [(1.0, 1.0), (0.25, 0.5), (1.0, 0.15)])
def test_joint_forward_matches_independent_requests_and_preserves_material(fixture, ratios):
    f = fixture
    originals = [[(p.key.clone(), p.value.clone()) for p in req] for req in f.material]
    plan = plans(f, ratios)
    expected = []
    for row in range(2):
        restore(f)
        expected.append(f.executor.forward(single_batch(f, row), plan[row], capture_kv=True))
    restore(f)
    for layer in f.model.model.layers.op_list:
        layer.mlp.rows.clear()
    result = f.executor.forward_batch(f.batch, plan, capture_kv=True)
    assert result.logits.shape == (2, 64)
    assert len(result.layer_kv) == 2
    offset, selected = 0, []
    for row, want in enumerate(expected):
        torch.testing.assert_close(result.logits[row], want.logits[0], rtol=1e-10, atol=1e-10)
        for actual_kv, expected_kv in zip(result.layer_kv[row], want.layer_kv, strict=True):
            torch.testing.assert_close(actual_kv.key, expected_kv.key, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(actual_kv.value, expected_kv.value, rtol=1e-10, atol=1e-10)
        selected.extend((want.selected_positions + offset).tolist())
        offset += f.lengths[row]
        diagnostic = result.diagnostics["per_request"][row]
        count, n = len(want.selected_positions), f.lengths[row]
        assert diagnostic["selected_count"] == count
        assert diagnostic["query_rows_by_layer"] == (n, count, count, count)
        assert diagnostic["kv_write_rows_by_layer"] == (n, n, count, count)
        assert set(plan[row].mandatory_positions).issubset(want.selected_positions.tolist())
        assert want.selected_positions[-1] == n - 1
    assert result.selected_positions.tolist() == selected
    assert result.diagnostics["batch_size"] == 2
    # A single layer invocation sees the whole batch, rather than separate request forwards.
    sparse_count = len(selected)
    assert [layer.mlp.rows for layer in f.model.model.layers.op_list] == [
        [sum(f.lengths)], [sparse_count], [sparse_count], [sparse_count]]
    assert core.get_global_ctx() is f.ctx and f.ctx.batch is f.batch
    assert [r.cached_len for r in f.batch.reqs] == [0, 0]
    for material, before in zip(f.material, originals, strict=True):
        for kv, (k, v) in zip(material, before, strict=True):
            assert torch.equal(kv.key, k) and torch.equal(kv.value, v)


def test_r1_matches_complete_exact_prefill_for_each_request(fixture):
    f = fixture
    restore(f)
    result = f.executor.forward_batch(f.batch, plans(f, (1.0, 1.0)), capture_kv=True)
    for row, ids in enumerate(f.ids):
        exact = full_prefill(f.reference, ids)
        torch.testing.assert_close(result.logits[row], exact.logits, rtol=1e-10, atol=1e-10)
        for got, want in zip(result.layer_kv[row], exact.kv, strict=True):
            torch.testing.assert_close(got.key, want.key, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(got.value, want.value, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("check_layer", [1, 2, 3])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("ratio", [.15, 1.0])
def test_loading_each_layer_on_demand_matches_preloaded_kv(fixture, check_layer, batched, ratio):
    f = fixture
    policy = tuple(replace(p, check_layer=check_layer) for p in plans(f, (ratio, ratio)))
    batch, plan = (f.batch, policy) if batched else (single_batch(f, 0), policy[0])
    forward = f.executor.forward_batch if batched else f.executor.forward
    restore(f)
    expected = forward(batch, plan, capture_kv=True)
    for tensor in f.ctx.kv_cache.keys + f.ctx.kv_cache.values:
        tensor.fill_(float("nan"))
    order = []

    class Loader:
        def before_layer(self, layer_id):
            order.append(("before", layer_id))
            if layer_id < check_layer:
                return
            for row, req in enumerate(batch.reqs):
                slots = f.ctx.page_table[req.table_idx, :req.device_len].long()
                kv = f.material[row][layer_id]
                f.ctx.kv_cache.keys[layer_id].view(-1, 2, 4)[slots] = kv.key
                f.ctx.kv_cache.values[layer_id].view(-1, 2, 4)[slots] = kv.value

        def after_layer(self, layer_id):
            order.append(("after", layer_id))

    result = forward(batch, plan, capture_kv=True, layer_loader=Loader())
    torch.testing.assert_close(result.logits, expected.logits, rtol=0, atol=0)
    assert torch.equal(result.selected_positions, expected.selected_positions)
    actual_kv = result.layer_kv if batched else (result.layer_kv,)
    expected_kv = expected.layer_kv if batched else (expected.layer_kv,)
    for actual, want in zip(actual_kv, expected_kv, strict=True):
        for a, b in zip(actual, want, strict=True):
            torch.testing.assert_close(a.key, b.key, rtol=0, atol=0)
            torch.testing.assert_close(a.value, b.value, rtol=0, atol=0)
    assert order == [(stage, layer) for layer in range(4) for stage in ("before", "after")]


def test_changing_other_request_cannot_change_first_requests_output(fixture):
    f = fixture
    restore(f)
    first = f.executor.forward_batch(f.batch, plans(f), capture_kv=True)
    restore(f)
    f.batch.input_ids[f.lengths[0]:] = (f.batch.input_ids[f.lengths[0]:] + 19) % 64
    second = f.executor.forward_batch(f.batch, plans(f), capture_kv=True)
    torch.testing.assert_close(first.logits[0], second.logits[0], rtol=0, atol=0)
    for a, b in zip(first.layer_kv[0], second.layer_kv[0], strict=True):
        assert torch.equal(a.key, b.key) and torch.equal(a.value, b.value)


@pytest.mark.parametrize("invalid", ["plan_count", "check_layer", "positions", "slots", "disabled"])
def test_malformed_batch_rejected_before_writing_kv(fixture, invalid):
    f = fixture
    plan = plans(f)
    if invalid == "plan_count":
        plan = plan[:1]
    elif invalid == "check_layer":
        plan = (plan[0], replace(plan[1], check_layer=2))
    elif invalid == "positions":
        f.batch.positions[-1] -= 1
    elif invalid == "slots":
        f.batch.out_loc[-1] = f.batch.out_loc[0]
    else:
        plan = (plan[0], replace(plan[1], enabled=False))
    with pytest.raises(ValueError):
        f.executor.forward_batch(f.batch, plan)
    assert f.ctx.kv_cache.writes == []


@pytest.mark.parametrize("failure", [RuntimeError("batch layer failed"), KeyboardInterrupt()])
def test_failed_batch_restores_stage_context_and_drains_before_reuse(fixture, failure):
    f = fixture
    restore(f)
    original = f.batch.positions, f.batch.out_loc, f.batch.input_ids, f.batch.attn_metadata
    f.executor.backend.failure = failure
    with pytest.raises(type(failure)):
        f.executor.forward_batch(f.batch, plans(f))
    assert f.executor.backend.synchronizations >= 1
    assert core.get_global_ctx() is f.ctx and f.ctx.batch is f.batch
    assert all(got is want for got, want in zip(
        (f.batch.positions, f.batch.out_loc, f.batch.input_ids, f.batch.attn_metadata), original))
