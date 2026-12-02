"""Explicit FlashInfer adapter for original-position sparse queries.

This module is never globally registered as a serving attention backend. CUDA and
FlashInfer are only needed when the adapter is constructed. Every request
plans a dense stage and a sparse stage once, then reuses the sparse metadata
for all remaining layers. Physical 16-token pages keep fi.py's token-slot,
logical page_size=1 view.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class PackedMetadata:
    wrapper: Any
    last_indices: torch.Tensor
    query_rows: int
    context_length: int
    packed_mask: torch.Tensor | None
    # Keep CPU/GPU planner inputs alive through asynchronous planning and run.
    planner_inputs: tuple[torch.Tensor, ...]

    def get_last_indices(self, bs: int) -> torch.Tensor:
        if bs != 1:
            raise ValueError("P1 supports one request per forward")
        return self.last_indices


class RecomputeAttentionBackend:
    """Request-private FA2 wrappers sharing the existing float workspace.

    The parent Engine and this adapter are used sequentially on one CUDA
    stream. Separate integer workspaces preserve each stage's plan. An event
    fences FlashInfer's pinned planner staging before a subsequent plan.
    ``profile`` is for an untimed diagnostic pass, not formal TTFT samples.
    """

    def __init__(self, ctx, model_config):
        if ctx.kv_cache.device.type != "cuda":
            raise ValueError("the P1 FlashInfer adapter requires CUDA")
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        from flashinfer.quantization import packbits

        self.pool = ctx.kv_cache
        self.config = model_config
        self.device = self.pool.device
        self.packbits = packbits
        workspace = getattr(ctx.attn_backend, "float_workspace_buffer", None)
        if workspace is None:
            raise ValueError("P1 requires the existing FlashInferBackend workspace")
        self.workspace = workspace
        self.wrappers = {
            sparse: BatchPrefillWithPagedKVCacheWrapper(
                workspace, kv_layout="NHD", backend="fa2"
            )
            for sparse in (False, True)
        }
        self.last_plan = torch.cuda.Event()
        self.last_plan.record()
        self.profile = False
        self.plan_count = 0
        self.mask_build_calls = 0
        self.profile_events: list[tuple[str, Any, Any]] = []
        self._planner_inputs: tuple[torch.Tensor, ...] = ()

    def _start_profile(self):
        if not self.profile:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _end_profile(self, name: str, start) -> None:
        if start is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.profile_events.append((name, start, end))

    def prepare(self, batch, *, context_length: int, full_indices, sparse: bool):
        count = len(batch.positions)
        if not 1 <= count <= context_length:
            raise ValueError("invalid P1 query/context lengths")
        if full_indices.ndim != 1 or len(full_indices) != context_length:
            raise ValueError("P1 needs one token-slot index per context token")
        if full_indices.device != self.device or batch.positions.device != self.device:
            raise ValueError("planner indices and positions must be on the KV device")
        packed = None
        if sparse:
            started = self._start_profile()
            allowed = torch.arange(context_length, device=self.device)[None, :] <= (
                batch.positions[:, None]
            )
            packed = self.packbits(allowed.flatten(), bitorder="little")
            self.mask_build_calls += 1
            self._end_profile("mask_pack", started)
        host = {"dtype": torch.int32, "device": "cpu", "pin_memory": True}
        qo_indptr = torch.tensor([0, count], **host)
        kv_indptr = torch.tensor([0, context_length], **host)
        last_page_len = torch.tensor([1], **host)
        seq_lens = torch.tensor([context_length], **host)
        indices = full_indices.to(dtype=torch.int32).contiguous()
        wrapper = self.wrappers[sparse]
        # plan mutates a pinned host staging area whose preceding H2D copy
        # must have completed; same-stream ordering alone cannot protect it.
        self.last_plan.synchronize()
        # Retain inputs even if planning is interrupted after partial enqueue
        # and before the returned metadata is attached to its Batch. The
        # executor drains the device before propagating that exception.
        self._planner_inputs = (
            qo_indptr, kv_indptr, last_page_len, seq_lens, indices,
            *((packed,) if packed is not None else ()),
        )
        started = self._start_profile()
        wrapper.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=indices,
            paged_kv_last_page_len=last_page_len,
            num_qo_heads=self.config.num_qo_heads,
            num_kv_heads=self.config.num_kv_heads,
            head_dim_qk=self.config.head_dim,
            page_size=1,
            packed_custom_mask=packed,
            causal=not sparse,
            pos_encoding_mode="NONE",
            seq_lens=seq_lens,
            q_data_type=self.pool.dtype,
            kv_data_type=self.pool.dtype,
            non_blocking=True,
        )
        self.last_plan.record()
        self.plan_count += 1
        self._end_profile("sparse_plan" if sparse else "dense_plan", started)
        metadata = PackedMetadata(
            wrapper,
            torch.tensor([count - 1], dtype=torch.int64, device=self.device),
            count,
            context_length,
            packed,
            (qo_indptr, kv_indptr, last_page_len, seq_lens, indices),
        )
        batch.attn_metadata = metadata
        return metadata

    def forward(self, q, k, v, layer_id: int, batch):
        self.pool.store_kv(k, v, batch.out_loc, layer_id)
        return self.run(q, layer_id, batch)

    def run(self, q, layer_id: int, batch):
        metadata = batch.attn_metadata
        if not isinstance(metadata, PackedMetadata):
            raise TypeError("missing P1 stage metadata")
        if len(q) != metadata.query_rows:
            raise ValueError("query rows disagree with stage metadata")
        caches = []
        for tensor in (self.pool.k_cache(layer_id), self.pool.v_cache(layer_id)):
            caches.append(tensor.view(-1, 1, tensor.shape[-2], tensor.shape[-1]))
        return metadata.wrapper.run(q=q, paged_kv_cache=tuple(caches))

    def synchronize(self) -> None:
        torch.cuda.synchronize(self.device)
