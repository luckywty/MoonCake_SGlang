"""Batch serving samples once and advances/scatters each row independently."""

from types import SimpleNamespace

import pytest
import torch
from minisgl.core import Batch, Req, SamplingParams
from minisgl.recompute.serving import ServingRecomputeDriver, recompute_workspace_bytes
from test_recompute_serving import Event


def make_driver(*, failure=False):
    reqs = [Req(torch.arange(n), i, 0, 1, i, SamplingParams(), None,
                cache_policy="REQUEST_ONLY") for i, n in enumerate((16, 32))]
    batch = Batch(reqs, "prefill")
    batch.padded_reqs = reqs
    plans = [SimpleNamespace(enabled=True, prompt_length=len(r.input_ids)) for r in reqs]
    calls = []
    logits = torch.tensor([[0.0, 4.0, 1.0], [5.0, 2.0, 0.0]])

    class Executor:
        def forward_batch(self, actual, policies):
            calls.append((actual, policies))
            if failure:
                raise RuntimeError("injected batch layer failure")
            return SimpleNamespace(logits=logits, diagnostics={"per_request": [{}, {}]})

        def synchronize(self):
            calls.append("drained")

    samples = []
    sampler = SimpleNamespace(prepare=lambda b: b,
        sample=lambda x, args: samples.append(x.clone()) or x.argmax(-1))
    scheduler = SimpleNamespace(token_pool=torch.full((2, 64), -1, dtype=torch.int32),
        engine=SimpleNamespace(model=None, ctx=None, sampler=sampler, stream="stream"))
    driver = ServingRecomputeDriver(scheduler, None, executor_factory=lambda *a: Executor(),
                                    event_factory=Event)
    return driver, scheduler, batch, plans, calls, samples


def test_batch_samples_once_and_writes_distinct_token_rows():
    driver, s, batch, plans, calls, samples = make_driver()
    result = driver.forward_batch(batch, plans)
    assert len(calls) == len(samples) == 1 and calls[0][0] is batch
    assert result.next_tokens_cpu.tolist() == [1, 0]
    assert [r.cached_len for r in batch.reqs] == [16, 32]
    assert [r.device_len for r in batch.reqs] == [17, 33]
    assert s.token_pool[0, 16] == 1 and s.token_pool[1, 32] == 0
    assert int((s.token_pool != -1).sum()) == 2
    assert result.copy_done_event.records == ["stream"]


def test_batch_failure_does_not_sample_or_advance_any_request():
    driver, _, batch, plans, calls, samples = make_driver(failure=True)
    with pytest.raises(RuntimeError, match="layer failure"):
        driver.forward_batch(batch, plans)
    assert not samples and [r.cached_len for r in batch.reqs] == [0, 0]
    assert calls[-1] == "drained"


def test_mixed_exact_request_is_rejected_before_batch_forward():
    driver, _, batch, plans, calls, samples = make_driver()
    batch.reqs[1].cache_policy = "EXACT"
    with pytest.raises(ValueError, match="REQUEST_ONLY"):
        driver.forward_batch(batch, plans)
    assert not calls and not samples


def test_workspace_counts_sum_of_sequence_squares_and_total_rows():
    config = SimpleNamespace(pd_enable_selective_recompute=True,
        pd_recompute_workspace_mib=64, pd_recompute_max_batch_size=4,
        pd_recompute_batch_tokens=4096, max_extend_tokens=4096, max_seq_len=1024,
        model_config=SimpleNamespace(num_kv_heads=8, head_dim=128))
    with pytest.raises(ValueError, match="workspace"):
        recompute_workspace_bytes(config)
