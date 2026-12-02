"""Real SHM multi-row service lifecycle with a CPU model, never GPU proof."""

from uuid import uuid4

import pytest
import torch
from minisgl.core import Batch, Req, SamplingParams
from minisgl.disagg.control import StartRequest
from minisgl.disagg.pool_handoff_protocol import parse_handoff_descriptor
from minisgl.disagg.recompute_protocol import RECOMPUTE_PREFILL_OP, RecomputeRequestPolicy
from minisgl.disagg.shared_dram_directory import SharedDramClient
from pd_cache_reference import cpu_radix_compare  # noqa: F401
from test_pd_pool_handoff import ServiceChannel
from test_pd_recompute_handoff import SOURCE, complete, large_scheduler, recompute_cluster
from test_pd_shared_history import until
from test_pd_shm import fake_cuda  # noqa: F401


SECOND_SOURCE = tuple(range(2, 18)) * 16
TARGETS = ((21,) * 16 + SOURCE + (22,) * 5,
           (23,) * 32 + SECOND_SOURCE + (24,) * 5)


def accurate_outputs(tokens, count=4):
    engine = large_scheduler("prefill").engine
    ids, result = list(tokens), []
    for _ in range(count):
        req = Req(torch.tensor(ids, dtype=torch.int32), 0, 0, 1, 0, SamplingParams(), None)
        batch = Batch([req], "prefill")
        batch.input_ids = req.input_ids
        batch.positions = torch.arange(len(ids), dtype=torch.int32)
        batch.out_loc = torch.arange(len(ids), dtype=torch.int32)
        engine.page_table[0, :len(ids)] = batch.out_loc
        token = int(engine.forward_batch(batch, None).next_tokens_cpu[0])
        ids.append(token)
        result.append(token)
    return result


def prepare_batch(p, d):
    complete(p, d, SOURCE)
    complete(p, d, SECOND_SOURCE)
    p.s.prefill_budget = p.recompute_batch_tokens = 1024
    p.recompute_max_batch_size = 4
    p.batch_wait = 0
    channels, requests = [], []
    for i, ids in enumerate(TARGETS):
        request = StartRequest(str(uuid4()), i, ids, 4, True)
        channel = ServiceChannel(p, (p, d))
        channel.send({"op": RECOMPUTE_PREFILL_OP, "request": request.to_object(),
                      "policy": RecomputeRequestPolicy(ratio=1.0 if i == 0 else 0.3).to_object()})
        channels.append(channel)
        requests.append(request)
    p._drain_commands()
    # Drive copies and metadata on the single service owner without starting a forward.
    until(lambda: len([c for c in p.contexts.values() if c.phase == "pool_recompute_ready"]) == 2,
          step=p._progress)
    return channels, requests


def install_and_decode(p, d, directory, pool, channels, requests):
    until(lambda: all(channel.session.outbox.qsize() for channel in channels), step=p.step)
    messages = [channel.session.outbox.get_nowait() for channel in channels]
    assert all(message["status"] == "pool_handoff" for message in messages), messages
    descriptors = [parse_handoff_descriptor(message["descriptor"]) for message in messages]
    proxy = SharedDramClient(pool.manifest, domain_id=p.shared_spec.domain_id)
    dchannels = []
    try:
        for channel, descriptor in zip(channels, descriptors, strict=True):
            proxy.call("handoff_adopt", handoff_pin_token=descriptor.handoff_pin_token)
            channel.send({"op": "handoff_adopted", "transfer_id": descriptor.request.transfer_id})
        until(lambda: not p.contexts, step=p.step)
        for descriptor in descriptors:
            channel = ServiceChannel(d, (p, d))
            channel.send({"op": "admit_from_shared_pool", "attempt_id": str(uuid4()),
                          "descriptor": descriptor.to_object()})
            dchannels.append(channel)
        d._drain_commands()
        # Hold Decode forwards until all rows are installed to inspect an actual multi-row batch.
        until(lambda: len(d.contexts) == len(requests)
              and all(c.phase == "decode" for c in d.contexts.values()), step=d._progress)
        assert directory.health()["temporary_pages"] == 0
        assert directory.health()["handoff_reserved_pages"] == 0
        d.decode_observation.reset()
        until(lambda: not d.contexts, step=d.step)
        outputs = []
        for channel, descriptor in zip(dchannels, descriptors, strict=True):
            values = [descriptor.first_token_id]
            while not channel.session.outbox.empty():
                message = channel.session.outbox.get_nowait()
                if message["status"] == "token":
                    values.append(message["token_id"])
            assert len(values) == 4
            outputs.append(values)
        return descriptors, outputs
    finally:
        for channel in channels + dchannels:
            channel.close()
        proxy.close(drained=True)


@pytest.mark.parametrize("cancel_ready", [False, True])
def test_multi_request_final_kv_handoff_and_queued_cancel_are_isolated(cpu_radix_compare, cancel_ready):  # noqa: F811
    expected = [accurate_outputs(ids) for ids in TARGETS]
    with recompute_cluster() as (p, d, directory, pool, trace):
        calls = []

        def forward(batch, plans):
            until(lambda: directory.health()["fragment_source_reserved_pages"] == 0)
            calls.append((batch.size, tuple(plan.ratio for plan in plans)))
            output = p.s.engine.forward_batch(batch, None)
            for i, req in enumerate(batch.reqs):
                p.s.token_pool[req.table_idx, req.cached_len] = output.next_tokens_gpu[i]
            return output

        p.s.recompute_forward_batch = forward
        channels, requests = prepare_batch(p, d)
        if cancel_ready:
            cancelled = channels.pop(0)
            requests.pop(0)
            cancelled.close()
            until(lambda: cancelled.session not in p.contexts, step=p._progress)
            expected = expected[1:]
        descriptors, outputs = install_and_decode(p, d, directory, pool, channels, requests)
        assert outputs == expected
        expected_calls = [(1, (0.3,))] if cancel_ready else [(2, (1.0, 0.3))]
        assert calls == expected_calls
        metrics = [desc.diagnostics["metrics"] for desc in descriptors]
        assert all(item["batch_size"] == len(requests) for item in metrics)
        assert len({item["batch_sequence"] for item in metrics}) == 1
        observation = d.health()["decode_observation"]
        assert observation["max_batch_rows"] == len(requests)
        assert observation["mean_rows_during_forward"] == pytest.approx(len(requests))
        assert all(set(event["request_ids"]) <= {r.transfer_id for r in requests}
                   for event in observation["recent_batches"])
        assert directory.health()["fragment_source_reserved_pages"] == 0
        assert directory.health()["temporary_pages"] == 0
        assert p.s.table_manager.available_size == d.s.table_manager.available_size == 4


def test_failed_shared_forward_reclaims_every_member_after_one_completion_boundary(cpu_radix_compare):  # noqa: F811
    with recompute_cluster() as (p, d, directory, _, _):
        def fail(batch, plans):
            raise RuntimeError("injected joint forward failure")

        p.s.recompute_forward_batch = fail
        channels, _ = prepare_batch(p, d)
        until(lambda: not p.contexts, step=p.step)
        for channel in channels:
            message = channel.session.outbox.get_nowait()
            assert message["status"] == "error" and "joint forward" in message["error"]
            channel.close()
        assert directory.health()["fragment_source_reserved_pages"] == 0
        assert directory.health()["handoff_reserved_pages"] == directory.health()["temporary_pages"] == 0
        assert p.s.table_manager.available_size == 4
