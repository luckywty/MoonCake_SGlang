"""Serving adapter state progression, using the deterministic CPU model."""

from types import SimpleNamespace

import pytest
import torch
from minisgl.recompute.serving import ServingRecomputeDriver, recompute_workspace_bytes
from test_recompute_executor import fixture, plan_for  # noqa: F401


class Event:
    def __init__(self):
        self.records = []

    def record(self, stream):
        self.records.append(stream)


def driver(f):
    calls = []
    token_pool = torch.zeros((1, 96), dtype=torch.int32)
    sampler = SimpleNamespace(prepare=lambda batch: object())

    def sample(logits, args):
        calls.append(logits.clone())
        return logits.argmax(-1)

    sampler.sample = sample
    scheduler = SimpleNamespace(
        device=torch.device("cpu"), token_pool=token_pool,
        engine=SimpleNamespace(ctx=f.ctx, model=f.model, stream="stream", sampler=sampler),
    )
    result = ServingRecomputeDriver(
        scheduler, f.config, executor_factory=lambda *args: f.executor, event_factory=Event,
    )
    return result, scheduler, calls


def test_one_model_call_one_sample_and_one_length_advance(fixture):  # noqa: F811
    f = fixture
    f.batch.reqs[0].cache_policy = "REQUEST_ONLY"
    d, scheduler, calls = driver(f)
    before = (f.batch.reqs[0].cached_len, f.batch.reqs[0].device_len)
    output = d.forward(f.batch, plan_for(f))
    assert len(calls) == 1 and before == (0, 48)
    assert (f.batch.reqs[0].cached_len, f.batch.reqs[0].device_len) == (48, 49)
    assert output.next_tokens_cpu.shape == (1,)
    assert output.next_tokens_cpu.dtype == torch.int32
    assert scheduler.token_pool[0, 48] == output.next_tokens_gpu[0]
    assert output.copy_done_event.records == ["stream"]
    assert d.last_diagnostics["kv_write_rows_by_layer"][:2] == (48, 48)
    assert f.ctx.batch is f.batch and f.batch.attn_metadata is f.metadata


def test_adapter_refuses_accurate_request_identity_before_forward(fixture):  # noqa: F811
    d, scheduler, calls = driver(fixture)
    with pytest.raises(ValueError, match="REQUEST_ONLY"):
        d.forward(fixture.batch, plan_for(fixture))
    assert not calls and fixture.batch.reqs[0].cached_len == 0


def test_failed_forward_restores_context_and_does_not_advance_or_sample(fixture):  # noqa: F811
    f = fixture
    f.batch.reqs[0].cache_policy = "REQUEST_ONLY"
    d, _, calls = driver(f)
    f.executor.backend.failure = RuntimeError("layer failure")
    with pytest.raises(RuntimeError, match="layer failure"):
        d.forward(f.batch, plan_for(f))
    assert not calls and f.batch.reqs[0].cached_len == 0 and f.batch.reqs[0].device_len == 48
    assert f.ctx.batch is f.batch and f.batch.attn_metadata is f.metadata


def test_disabled_feature_reserves_no_memory_or_model_inspection():
    assert recompute_workspace_bytes(SimpleNamespace(pd_enable_selective_recompute=False)) == 0


def test_workspace_budget_has_a_geometry_lower_bound():
    config = SimpleNamespace(
        pd_enable_selective_recompute=True, pd_recompute_workspace_mib=512,
        max_seq_len=8192, model_config=SimpleNamespace(num_kv_heads=8, head_dim=128),
    )
    assert recompute_workspace_bytes(config) == 512 * 1024**2
    config.pd_recompute_workspace_mib = 1
    with pytest.raises(ValueError, match="workspace"):
        recompute_workspace_bytes(config)
