"""Whole-prompt batching, bounded fairness and cancellation are independent of CUDA."""

import threading
import time
from types import SimpleNamespace

import pytest
import torch
from minisgl.core import Req, SamplingParams
from minisgl.disagg.recompute_service import RecomputeServiceMixin
from minisgl.disagg.fragment_index import FragmentMatch
from minisgl.disagg.service import WorkerService
from minisgl.recompute.config import RecomputeConfig
from minisgl.recompute.reference import build_plan


def context(uid, length=32, *, check_layer=1, ratio=.15, age=1):
    plan = build_plan(length, [(0, length)], RecomputeConfig(
        enabled=True, check_layer=check_layer, ratio=ratio, min_hit_tokens=16, fragment_tokens=16), 4)
    req = Req(torch.arange(length, dtype=torch.int32), uid, 0, 1, uid, SamplingParams(),
              SimpleNamespace(cached_len=0), cache_policy="REQUEST_ONLY")
    return SimpleNamespace(
        uid=uid, req=req, phase="pool_recompute_ready", allocated=length,
        request=SimpleNamespace(prompt_ids=tuple(range(length))), recompute_plan=plan,
        recompute_policy=SimpleNamespace(ratio=ratio), fragment_matches=(), fragment_load_ms=1,
        recompute_ready_at=time.monotonic() - age, enqueued_at=time.monotonic() - age,
        session=SimpleNamespace(cancelled=threading.Event()), success=False)


def service(contexts, *, max_batch=4, budget=64, batch_callback=True):
    result = RecomputeServiceMixin()
    result.contexts = {c.uid: c for c in contexts}
    result.recompute_max_batch_size = max_batch
    result.recompute_batch_tokens = budget
    result.recompute_enabled, result.batch_wait = True, 0
    result._recompute_batch_sequence = 0
    result.stats, result.trace = {}, []
    result.s = SimpleNamespace(device=torch.device("cpu"), prefill_budget=budget,
        engine=SimpleNamespace(page_table=torch.arange(8 * 128, dtype=torch.int32).reshape(8, 128)))
    result._relocate_fragments = lambda ctx: result.trace.append(("relocate", ctx.uid))
    result._wait_compute = lambda event: result.trace.append(("fence",))
    result._fence_failed_compute = lambda: result.trace.append(("failure_fence",))
    result._prefill_result = lambda ctx, req, token: result.trace.append(("result", ctx.uid, int(token[0])))
    result._cancel = lambda ctx: result.trace.append(("cancel", ctx.uid))
    result._fail = lambda session, exc: result.trace.append(("failed", str(exc)))
    result.s.decode_manager = SimpleNamespace(remove_req=lambda req: None)

    def forward(batch, plans):
        result.trace.append(("forward", tuple(r.uid for r in batch.reqs),
                             batch.positions.tolist(), batch.out_loc.tolist()))
        for req in batch.reqs:
            req.complete_one()
        return SimpleNamespace(next_tokens_cpu=torch.tensor([r.uid for r in batch.reqs]),
                               copy_done_event=object())

    if batch_callback:
        result.s.recompute_forward_batch = forward
    result.s.recompute_forward = lambda batch, plan: forward(batch, (plan,))
    return result


def test_same_layer_batch_obeys_full_prompt_sum_and_request_limit():
    contexts = [context(1, 32, age=3), context(2, 32, age=2), context(3, 16)]
    s = service(contexts, budget=48)
    assert [c.uid for c in s._select_recompute_batch()] == [1, 3]
    s.recompute_max_batch_size = 1
    assert [c.uid for c in s._select_recompute_batch()] == [1]
    assert all(c.req.cached_len == 0 and c.phase == "pool_recompute_ready" for c in contexts)


def test_check_layer_fifo_and_cancelled_head_do_not_mix_or_block_other_requests():
    contexts = [context(1, check_layer=2, age=3), context(2, age=2), context(3)]
    s = service(contexts, budget=96)
    assert [c.uid for c in s._select_recompute_batch()] == [1]
    contexts[0].session.cancelled.set()
    assert [c.uid for c in s._select_recompute_batch()] == [2, 3]


def test_one_forward_combines_two_rows_and_keeps_each_request_position_origin():
    first, second = context(1, 32, ratio=.15), context(2, 16, ratio=.7)
    s = service([first, second], budget=64)
    assert s._recompute_prefill()
    calls = [v for v in s.trace if v[0] == "forward"]
    assert len(calls) == 1 and calls[0][1] == (1, 2)
    assert calls[0][2] == list(range(32)) + list(range(16))
    assert calls[0][3] == list(range(128, 160)) + list(range(256, 272))
    assert [v[:2] for v in s.trace if v[0] == "result"] == [("result", 1), ("result", 2)]
    assert all(c.req.cached_len == len(c.request.prompt_ids) for c in (first, second))
    metrics = [c.recompute_diagnostics["metrics"] for c in (first, second)]
    assert all(m["batch_size"] == 2 and m["batch_tokens"] == 48 for m in metrics)
    assert metrics[0]["batch_sequence"] == metrics[1]["batch_sequence"] == 1
    assert not s._select_recompute_batch()


def test_legacy_single_callback_is_never_repeated_to_claim_a_batch():
    s = service([context(1), context(2)], batch_callback=False)
    assert s._recompute_prefill()
    calls = [v for v in s.trace if v[0] == "forward"]
    assert len(calls) == 1 and len(calls[0][1]) == 1
    assert sum(c.phase == "pool_recompute_ready" for c in s.contexts.values()) == 1


def test_batch_wait_is_bounded_and_full_batch_does_not_wait():
    contexts = [context(1, age=0)]
    s = service(contexts)
    s.batch_wait = 1
    assert not s._select_recompute_batch()
    contexts[0].recompute_ready_at -= 2
    assert [c.uid for c in s._select_recompute_batch()] == [1]
    contexts[0].recompute_ready_at = time.monotonic()
    s.recompute_max_batch_size = 1
    assert [c.uid for c in s._select_recompute_batch()] == [1]


def test_accuracy_and_recompute_have_bounded_alternating_turns():
    s = service([])
    trace = []
    s._prefill = lambda: trace.append("accurate") or True
    s._recompute_prefill = lambda: trace.append("recompute") or True
    for _ in range(6):
        assert s._schedule_prefill()
    assert trace == ["accurate", "recompute"] * 3


def test_empty_accurate_turn_does_not_idle_a_ready_fusion_batch():
    s = service([])
    trace = []
    s._prefill = lambda: trace.append("empty") or False
    s._recompute_prefill = lambda: trace.append("recompute") or True
    assert s._schedule_prefill()
    assert trace == ["empty", "recompute"]


def test_cancel_during_forward_only_cancels_that_member_after_fence():
    first, second = context(1), context(2)
    s = service([first, second])
    original = s.s.recompute_forward_batch

    def forward(batch, plans):
        result = original(batch, plans)
        first.session.cancelled.set()
        return result

    s.s.recompute_forward_batch = forward
    assert s._recompute_prefill()
    assert ("cancel", 1) in s.trace and ("result", 2, 2) in s.trace
    assert not any(v[0] == "result" and v[1] == 1 for v in s.trace)
    assert s.trace.index(("fence",)) < s.trace.index(("cancel", 1))


def test_forward_error_fences_before_failing_only_selected_members():
    first, second, other = context(1, age=3), context(2, age=2), context(3, check_layer=2)
    s = service([first, second, other])
    s.s.recompute_forward_batch = lambda *a: (_ for _ in ()).throw(RuntimeError("forward failed"))
    assert s._recompute_prefill()
    assert s.trace.count(("failure_fence",)) == 1
    assert len([v for v in s.trace if v[0] == "failed"]) == 2
    assert other.phase == "pool_recompute_ready"
    assert not any(v[0] == "result" for v in s.trace)


def test_cancelled_inflight_member_cannot_be_freed_until_the_shared_event_completes():
    first, second = context(1), context(2)
    s = service([first, second])
    done, entered = threading.Event(), threading.Event()
    errors = []
    original = s.s.recompute_forward_batch

    def forward(batch, plans):
        result = original(batch, plans)
        first.session.cancelled.set()
        result.copy_done_event = SimpleNamespace(query=done.is_set)
        return result

    def wait(event):
        entered.set()
        WorkerService._wait_compute(s, event)
        s.trace.append(("fence",))

    def run():
        try:
            s._recompute_prefill()
        except BaseException as error:
            errors.append(error)

    s.pool_handoff = True
    s._drain_commands = lambda: None
    s._pool_progress = lambda **kwargs: None
    s.s.recompute_forward_batch, s._wait_compute = forward, wait
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(2)
        assert first.phase == second.phase == "pool_recompute_computing"
        assert not any(v[0] in ("cancel", "result") for v in s.trace)
    finally:
        done.set()
        thread.join(2)
    assert not thread.is_alive() and not errors
    assert s.trace.index(("fence",)) < s.trace.index(("cancel", 1))
    assert ("result", 2, 2) in s.trace


def test_full_prompt_budget_is_checked_before_source_or_output_grants():
    s = RecomputeServiceMixin()
    s.s = SimpleNamespace(prefill_budget=512, layout=SimpleNamespace(layers=4))
    s.recompute_batch_tokens = 128
    s._fragment_collect = lambda ctx: [FragmentMatch("source", 0, 0).to_object()]
    s._pool_rpc = lambda *a, **k: pytest.fail("oversized full prompt cannot claim")
    ctx = SimpleNamespace(phase="pool_fragment_lookup", fragment_release=None,
                          fragment_grant=None, request=SimpleNamespace(prompt_ids=tuple(range(256))),
                          recompute_policy=SimpleNamespace(ratio=.1, check_layer=1, min_hit_tokens=256))
    s._recompute_progress_context(ctx)
    assert ctx.phase == "pool_hash" and ctx.recompute_policy is None
    assert ctx.recompute_diagnostics["fallback_reason"] == "whole_prompt_budget"


@pytest.mark.parametrize("config", [{"recompute_max_batch_size": 0},
                                    {"recompute_max_batch_size": True},
                                    {"recompute_batch_tokens": -1},
                                    {"recompute_batch_tokens": True}])
def test_invalid_batch_limits_cannot_create_scheduler_state(config):
    s = RecomputeServiceMixin()
    s.s = SimpleNamespace(device=torch.device("cpu"), prefill_budget=512)
    with pytest.raises(ValueError, match="batch"):
        s._init_pool_recompute(config)
