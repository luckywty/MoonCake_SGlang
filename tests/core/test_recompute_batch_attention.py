"""Public FlashInfer ragged-plan inputs; CPU inspection is not GPU validation."""

from types import SimpleNamespace

import pytest
import torch
from minisgl.recompute.attention import RecomputeAttentionBackend


class Event:
    def __init__(self):
        self.waited = self.recorded = 0

    def synchronize(self):
        self.waited += 1

    def record(self):
        self.recorded += 1


@pytest.fixture
def backend(monkeypatch):
    tensor, ones = torch.tensor, torch.ones

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return tensor(*args, **kwargs)

    def cpu_ones(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return ones(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch, "ones", cpu_ones)
    b = RecomputeAttentionBackend.__new__(RecomputeAttentionBackend)
    b.device, b.pool = torch.device("cpu"), SimpleNamespace(dtype=torch.bfloat16)
    b.config = SimpleNamespace(num_qo_heads=4, num_kv_heads=2, head_dim=4)
    calls = []
    b.wrappers = {key: SimpleNamespace(plan=lambda **kwargs: calls.append(kwargs))
                  for key in (False, True)}
    b.last_plan = Event()
    b.profile, b.plan_count, b.mask_build_calls = False, 0, 0
    b.calls = calls
    return b


def test_original_position_masks_are_concatenated_as_independent_unpadded_boolean_segments(backend):
    b = backend
    positions = torch.tensor([0, 4, 1, 5, 8])
    batch = SimpleNamespace(reqs=[object(), object()], positions=positions)
    indices = torch.arange(14).flip(0)
    meta = b.prepare_batch(batch, context_lengths=(5, 9), full_indices=indices,
                           query_lengths=(2, 3), sparse=True)
    call = b.calls[0]
    assert call["qo_indptr"].tolist() == [0, 2, 5]
    assert call["paged_kv_indptr"].tolist() == [0, 5, 14]
    assert call["seq_lens"].tolist() == [5, 9]
    assert call["paged_kv_last_page_len"].tolist() == [1, 1]
    assert call["page_size"] == 1 and call["causal"] is False
    assert call["packed_custom_mask"] is None
    expected = torch.cat([
        (torch.arange(5)[None] <= positions[:2, None]).flatten(),
        (torch.arange(9)[None] <= positions[2:, None]).flatten(),
    ])
    assert call["custom_mask"].dtype is torch.bool
    assert torch.equal(call["custom_mask"], expected)
    # 10 and 27 bits are deliberately not byte-aligned. FlashInfer owns the
    # conversion to segmented bytes; this adapter must not insert guessed gaps.
    assert len(call["custom_mask"]) == 37
    assert meta.get_last_indices(2).tolist() == [1, 4]
    assert any(tensor is call["custom_mask"] for tensor in b._planner_inputs)
    assert b.last_plan.waited == b.last_plan.recorded == 1
    with pytest.raises(ValueError):
        meta.get_last_indices(1)


def test_dense_ragged_stage_preserves_per_request_lengths_without_custom_mask(backend):
    b = backend
    batch = SimpleNamespace(reqs=[object(), object()],
                            positions=torch.cat((torch.arange(5), torch.arange(9))))
    meta = b.prepare_batch(batch, context_lengths=(5, 9), full_indices=torch.arange(14),
                           query_lengths=(5, 9), sparse=False)
    assert b.calls[0]["causal"] is True
    assert b.calls[0]["custom_mask"] is None
    assert meta.get_last_indices(2).tolist() == [4, 13]


@pytest.mark.parametrize("lengths,queries", [((5,), (2,)), ((5, 9), (0, 3)),
                                             ((5, 9), (6, 3)), ((5, 9), (2,))])
def test_bad_ragged_geometry_cannot_mutate_wrapper_plan(backend, lengths, queries):
    batch = SimpleNamespace(reqs=[object(), object()], positions=torch.tensor([0, 4, 1, 5, 8]))
    with pytest.raises(ValueError):
        backend.prepare_batch(batch, context_lengths=lengths, full_indices=torch.arange(14),
                              query_lengths=queries, sparse=True)
    assert not backend.calls
