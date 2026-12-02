"""Explicit, single-process P1 runtime; never registered with serving.

Imports of Torch, Transformers and FlashInfer are delayed until construction.
The runtime owns one model and a fixed private KV pool. It reads an existing
local checkpoint in place; it never downloads or copies checkpoint files.
"""

from __future__ import annotations

import functools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch

    from minisgl.core import Batch

    from .types import LayerKV


@dataclass(frozen=True)
class FragmentMapping:
    source_start: int
    target_start: int
    length: int


def validate_model_path(model_path: str | Path) -> Path:
    """Accept only an existing local config plus safetensors checkpoint."""
    path = Path(model_path).expanduser().resolve()
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("model_path must be a local directory containing config.json")
    if not any(path.glob("*.safetensors")):
        raise ValueError("the local model directory must contain safetensors weights")
    return path


def validate_mappings(
    mappings: Sequence[FragmentMapping],
    source_length: int,
    target_length: int,
    page_size: int = 16,
    fragment_tokens: int = 256,
) -> tuple[FragmentMapping, ...]:
    """Validate aligned full fragments; repeated source ranges are allowed."""
    if any(type(n) is not int or n < 1 for n in (source_length, target_length)):
        raise ValueError("source and target lengths must be positive integers")
    if page_size != 16 or fragment_tokens != 256:
        raise ValueError("P1 requires 16-token pages and 256-token source fragments")
    result = tuple(mappings)
    targets: list[tuple[int, int]] = []
    for mapping in result:
        if not isinstance(mapping, FragmentMapping):
            raise ValueError("mappings must contain FragmentMapping values")
        start, target, length = mapping.source_start, mapping.target_start, mapping.length
        if any(type(n) is not int for n in (start, target, length)):
            raise ValueError("mapping offsets and lengths must be integers")
        if (
            start < 0 or target < 0 or length < 256
            or start % fragment_tokens or target % page_size or length % fragment_tokens
            or start + length > source_length or target + length > target_length
        ):
            raise ValueError("mapping is outside the source/target or not fragment/page aligned")
        targets.append((target, target + length))
    targets.sort()
    if any(left[1] > right[0] for left, right in zip(targets, targets[1:])):
        raise ValueError("target fragment ranges must not overlap")
    return result


def estimate_runtime_bytes(
    *,
    max_tokens: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    reserve_bytes: int = 2 * 1024**3,
    dtype_bytes: int = 2,
) -> dict[str, int]:
    """Conservative fixed-pool budget, excluding weights measured separately.

    The reserve includes temporary model activations and allocator/driver
    headroom; this is a preflight estimate, not a measured peak guarantee.
    """
    for value in (max_tokens, num_layers, num_kv_heads, head_dim, dtype_bytes):
        if type(value) is not int or value < 1:
            raise ValueError("memory dimensions must be positive integers")
    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("reserve_bytes must be a nonnegative integer")
    pages = math.ceil(max_tokens / 16) + 1
    kv = 2 * num_layers * pages * 16 * num_kv_heads * head_dim * dtype_bytes
    # Full-selection endpoint bounds sparse mask space. Keep two stages plus
    # a temporary dense boolean mask and packed bytes in the estimate.
    mask = 2 * (max_tokens * max_tokens + math.ceil(max_tokens * max_tokens / 8))
    # A merged match can span the full prompt. Bound FP32 delta-RoPE
    # intermediates at that length, rather than assuming only one source block.
    staging = max_tokens * num_kv_heads * head_dim * (4 * 4 + 2 * dtype_bytes)
    scores = 3 * max_tokens * num_kv_heads * head_dim * 4
    workspace = 128 * 1024**2
    return {
        "num_pages_including_dummy": pages,
        "kv_bytes": kv,
        "mask_budget_bytes": mask,
        "restore_staging_bytes": staging,
        "score_budget_bytes": scores,
        "attention_workspace_bytes": workspace,
        "reserve_bytes": reserve_bytes,
        "required_after_weights_bytes": kv + mask + staging + scores + workspace + reserve_bytes,
    }


def rerotate_keys(
    keys: torch.Tensor,
    source_positions: torch.Tensor,
    target_positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    check_positions: bool = True,
) -> torch.Tensor:
    """Return private K rotated by target-minus-source using actual RoPE cache.

    The cache uses Mini-SGLang's NeoX [cos, sin] layout. Float32 intermediates
    are used for BF16/F16/F32 material; Float64 CPU fixtures retain Float64.
    No input is changed. Runtime mappings are checked on CPU before submission
    and then pass check_positions=False to avoid per-layer GPU->CPU waits.
    """
    import torch

    if (
        keys.ndim != 3 or keys.shape[-1] < 2 or keys.shape[-1] % 2
        or not keys.is_floating_point()
        or cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != keys.shape[-1]
        or not cos_sin_cache.is_floating_point() or cos_sin_cache.device != keys.device
    ):
        raise ValueError("invalid key geometry or RoPE cache")
    for positions in (source_positions, target_positions):
        if (
            positions.ndim != 1 or len(positions) != len(keys)
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("RoPE positions must be integer vectors, one per key")
        if check_positions and (
            bool(torch.any(positions < 0))
            or bool(torch.any(positions >= len(cos_sin_cache)))
        ):
            raise ValueError("RoPE position outside the actual cache")
    source = source_positions.to(device=keys.device, dtype=torch.int64)
    target = target_positions.to(device=keys.device, dtype=torch.int64)
    work_dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
    old_cos, old_sin = cos_sin_cache.index_select(0, source).to(work_dtype).chunk(2, dim=-1)
    new_cos, new_sin = cos_sin_cache.index_select(0, target).to(work_dtype).chunk(2, dim=-1)
    cosine = (new_cos * old_cos + new_sin * old_sin)[:, None, :]
    sine = (new_sin * old_cos - new_cos * old_sin)[:, None, :]
    first, second = keys.to(work_dtype).chunk(2, dim=-1)
    rotated = torch.cat((first * cosine - second * sine, second * cosine + first * sine), -1)
    result = rotated.to(keys.dtype)
    return torch.where((source == target)[:, None, None], keys, result)


def _checkpoint_bytes(path: Path) -> tuple[int, int]:
    """Read only safetensors headers, estimating the forced BF16 parameters."""
    files = sorted(path.glob("*.safetensors"))
    files = [p for p in files if p.name != "consolidated.safetensors"] or files
    total, largest = 0, 0
    dtype_bytes = {
        "BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
        "F16": 2, "BF16": 2, "F32": 4, "I32": 4, "U32": 4,
        "F64": 8, "I64": 8, "U64": 8,
    }
    for file in files:
        with file.open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ValueError(f"invalid safetensors header: {file.name}")
            length = int.from_bytes(length_bytes, "little")
            if not 2 <= length <= 64 * 1024**2:
                raise ValueError(f"invalid safetensors header length: {file.name}")
            header = json.loads(stream.read(length))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            shape = tensor.get("shape")
            if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError(f"invalid tensor shape in {file.name}")
            if tensor.get("dtype") not in dtype_bytes:
                raise ValueError(f"unsupported checkpoint dtype in {file.name}")
            elements = math.prod(shape)
            total += elements * 2
            largest = max(largest, elements * dtype_bytes[tensor["dtype"]])
    return total, largest


class OfflineRuntime:
    """One explicit P1 model, fixed private KV and no scheduler/IPC/cache index.

    Construction refuses an existing serving Context or TP identity. Use this
    in a fresh process, on one thread; serving and concurrent runtimes are not
    supported. close() restores the globals/stream this instance acquired.
    """

    def __init__(
        self,
        model_path: str | Path,
        max_tokens: int,
        device_index: int = 0,
        reserve_bytes: int = 2 * 1024**3,
    ) -> None:
        path = validate_model_path(model_path)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if type(device_index) is not int or device_index < 0:
            raise ValueError("device_index must be a nonnegative integer")
        if type(reserve_bytes) is not int or reserve_bytes < 0:
            raise ValueError("reserve_bytes must be nonnegative")

        import torch
        import minisgl.core as core
        import minisgl.distributed.info as tp_module

        if core._GLOBAL_CTX is not None or tp_module.try_get_tp_info() is not None:
            raise RuntimeError("OfflineRuntime requires a fresh process without serving Context/TP")
        if not torch.cuda.is_available():
            raise RuntimeError("P1 requires a real CUDA GPU; no model validation was performed")
        self._torch = torch
        self._core = core
        self._tp_module = tp_module
        self._closed = False
        self._owns_context = False
        self._owns_tp = False
        self._stream = None
        self._private_rope_cache = None
        self._inflight_sources = None
        self._snapshot_inflight_hosts = None
        self._restore_host_slots = None
        self._restore_gpu_stage = None
        self._restore_slot_events = [None, None]
        self.model = self.pool = self.ctx = None
        self.max_tokens = max_tokens
        self.model_path = path
        self.diagnostics: dict = {}
        self._previous_device = torch.cuda.current_device()
        self._previous_stream = torch.cuda.current_stream(self._previous_device)
        try:
            from transformers import AutoConfig
            from minisgl.attention.fi import FlashInferBackend
            from minisgl.distributed import set_tp_info
            from minisgl.kvcache import create_kvcache_pool
            from minisgl.models import ModelConfig, create_model, load_weight
            from minisgl.utils import torch_dtype
            import minisgl.layers.attention as attention_module
            import minisgl.layers.rotary as rotary_module

            config = AutoConfig.from_pretrained(
                str(path), local_files_only=True, trust_remote_code=False
            )
            self.model_config = ModelConfig.from_hf(config)
            mc = self.model_config
            if (
                mc.model_type != "qwen3" or mc.is_moe
                or mc.architectures != ["Qwen3ForCausalLM"]
                or mc.rotary_config.rotary_dim != mc.head_dim
                or mc.rotary_config.scaling not in (None, {})
            ):
                raise ValueError("P1 supports dense Qwen3 with full, unscaled RoPE only")
            if max_tokens > mc.rotary_config.max_position:
                raise ValueError("requested capacity exceeds the model's RoPE positions")

            self.device = torch.device("cuda", device_index)
            torch.cuda.set_device(self.device)
            self._stream = torch.cuda.Stream(device=self.device)
            torch.cuda.set_stream(self._stream)
            self.stream = self._stream
            set_tp_info(0, 1)
            self._owns_tp = True
            self._owned_tp = tp_module.try_get_tp_info()
            self.ctx = core.Context(page_size=16)
            core.set_global_ctx(self.ctx)
            self._owns_context = True

            budget = estimate_runtime_bytes(
                max_tokens=max_tokens, num_layers=mc.num_layers,
                num_kv_heads=mc.num_kv_heads, head_dim=mc.head_dim,
                reserve_bytes=reserve_bytes,
            )
            weights, largest_weight = _checkpoint_bytes(path)
            free_before, total = torch.cuda.mem_get_info(self.device)
            # The existing loader can hold the raw tensor and a TP=1 clone
            # before merging/casting. Reserve for both without a second model.
            transient = 2 * largest_weight
            required = weights + transient + budget["required_after_weights_bytes"]
            self.diagnostics.update(
                model_path=str(path), dtype="bfloat16", tp_size=1, eager=True,
                device_name=torch.cuda.get_device_name(self.device),
                compute_capability=list(torch.cuda.get_device_capability(self.device)),
                max_tokens=max_tokens, estimated_bf16_weight_bytes=weights,
                weight_load_transient_bytes=transient,
                free_before_model_bytes=free_before, total_device_bytes=total,
                preflight_required_bytes=required, memory_budget=budget,
            )
            if required > free_before:
                raise RuntimeError(
                    f"P1 memory preflight failed: need approximately {required} bytes, "
                    f"only {free_before} bytes free; no automatic capacity reduction"
                )

            # get_rope is globally cached without a device key. Give the model
            # a private cache during construction, preserving existing caches
            # and all module aliases rather than clearing somebody else's.
            old_device = rotary_module._ROPE_DEVICE
            old_rope = rotary_module.get_rope
            old_attention_rope = attention_module.get_rope
            self._private_rope_cache = functools.cache(old_rope.__wrapped__)
            try:
                rotary_module.set_rope_device(self.device)
                rotary_module.get_rope = self._private_rope_cache
                attention_module.get_rope = self._private_rope_cache
                with torch.device("meta"), torch_dtype(torch.bfloat16):
                    self.model = create_model(mc)
            finally:
                rotary_module._ROPE_DEVICE = old_device
                rotary_module.get_rope = old_rope
                attention_module.get_rope = old_attention_rope
            self.model.load_state_dict({
                name: tensor.to(torch.bfloat16)
                for name, tensor in load_weight(str(path), self.device)
            })
            self._stream.synchronize()
            free_after, _ = torch.cuda.mem_get_info(self.device)
            self.diagnostics["free_after_model_bytes"] = free_after
            self.diagnostics["model_allocation_delta_bytes"] = free_before - free_after
            if budget["required_after_weights_bytes"] > free_after:
                raise RuntimeError("fixed KV/workspace budget does not fit after model loading")

            self.pool = create_kvcache_pool(
                mc, num_pages=budget["num_pages_including_dummy"], page_size=16,
                dtype=torch.bfloat16, device=self.device,
            )
            self.ctx.kv_cache = self.pool
            restore_shape = (2, max_tokens, mc.num_kv_heads, mc.head_dim)
            # Fixed slots are allocated at initialization, outside request
            # timing. Their CPU gather/copy usage remains inside restore timing.
            self._restore_host_slots = torch.empty(
                (2,) + restore_shape, dtype=torch.bfloat16, device="cpu", pin_memory=True
            )
            self._restore_gpu_stage = torch.empty(
                restore_shape, dtype=torch.bfloat16, device=self.device
            )
            self.diagnostics["restore_host_staging_bytes"] = (
                self._restore_host_slots.numel() * self._restore_host_slots.element_size()
            )
            aligned = (max_tokens + 31) // 32 * 32
            self.ctx.page_table = torch.zeros((1, aligned), dtype=torch.int32, device=self.device)
            self.ctx.page_table[0, :max_tokens] = torch.arange(
                max_tokens, dtype=torch.int32, device=self.device
            )
            self.ctx.attn_backend = FlashInferBackend(mc)
            self._stream.synchronize()
            self.diagnostics["free_after_runtime_bytes"] = torch.cuda.mem_get_info(self.device)[0]
        except BaseException:
            try:
                self.close()
            except BaseException as drain_error:
                # Preserve the original initialization error; close() still
                # restores globals in its finally block if CUDA draining fails.
                self.diagnostics["initialization_drain_error"] = str(drain_error)
            raise

    def _ensure_open(self) -> None:
        if self._closed or self.model is None or self.pool is None:
            raise RuntimeError("OfflineRuntime is closed or incompletely initialized")
        if self._inflight_sources is not None or self._snapshot_inflight_hosts is not None:
            raise RuntimeError("a previous transfer has no completion fence; drain with close()")
        if self._torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("OfflineRuntime operations must use its owned CUDA stream")

    def make_batch(self, token_ids, cached_len: int = 0) -> Batch:
        """Prepare a new request/batch; never mutate another request's progress."""
        self._ensure_open()
        torch = self._torch
        from minisgl.core import Batch, Req, SamplingParams

        if isinstance(token_ids, torch.Tensor):
            if token_ids.device.type != "cpu" or token_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("token_ids must be CPU integers")
            ids = token_ids.detach().clone().to(dtype=torch.int64)
        else:
            if any(type(token) is not int for token in token_ids):
                raise ValueError("token_ids must contain integers")
            ids = torch.tensor(token_ids, dtype=torch.int64, device="cpu")
        length = len(ids) if ids.ndim == 1 else 0
        if (
            not 0 < length <= self.max_tokens
            or type(cached_len) is not int or not 0 <= cached_len < length
            or bool(torch.any(ids < 0)) or bool(torch.any(ids >= self.model_config.vocab_size))
        ):
            raise ValueError("invalid token vector, capacity or cached_len")
        req = Req(
            input_ids=ids, table_idx=0, cached_len=cached_len, output_len=1, uid=0,
            sampling_params=SamplingParams(max_tokens=1, ignore_eos=True), cache_handle=None,
        )
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = [req]
        batch.input_ids = ids[cached_len:].to(self.device, non_blocking=True)
        batch.positions = torch.arange(cached_len, length, dtype=torch.int64, device=self.device)
        batch.out_loc = batch.positions.to(dtype=torch.int32)
        return batch

    def snapshot_kv(self, length: int) -> tuple[LayerKV, ...]:
        """Copy valid KV to independent pinned CPU material, with a D2H barrier."""
        self._ensure_open()
        if type(length) is not int or not 0 < length <= self.max_tokens:
            raise ValueError("invalid KV snapshot length")
        torch = self._torch
        from .types import LayerKV

        result = []
        # Strong references must exist before each async destination is used;
        # a Python/CUDA exception is never interpreted as a DMA fence.
        self._snapshot_inflight_hosts = []
        try:
            for layer in range(self.model_config.num_layers):
                pair = []
                for tensor in (self.pool.k_cache(layer), self.pool.v_cache(layer)):
                    tensor = tensor.flatten(0, 1)[:length]
                    host = torch.empty(
                        tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True
                    )
                    pair.append(host)
                    self._snapshot_inflight_hosts.append(host)
                    host.copy_(tensor, non_blocking=True)
                result.append(LayerKV(*pair))
            done = torch.cuda.Event()
            done.record()
            done.synchronize()
            self._snapshot_inflight_hosts = None
            return tuple(result)
        except BaseException:
            try:
                self._stream.synchronize()
            except BaseException as drain_error:
                self.diagnostics["snapshot_drain_error"] = str(drain_error)
            else:
                self._snapshot_inflight_hosts = None
            raise

    def snapshot_gpu(self, length: int) -> tuple[LayerKV, ...]:
        """Optional private GPU snapshot for validation, excluded from timing."""
        self._ensure_open()
        if type(length) is not int or not 0 < length <= self.max_tokens:
            raise ValueError("invalid KV snapshot length")
        from .types import LayerKV

        return tuple(
            LayerKV(
                self.pool.k_cache(layer).flatten(0, 1)[:length].clone(),
                self.pool.v_cache(layer).flatten(0, 1)[:length].clone(),
            )
            for layer in range(self.model_config.num_layers)
        )

    def restore_material(
        self, source_kv: Sequence[LayerKV], matches: Sequence[FragmentMapping]
    ) -> dict:
        """Read only matched host pages; re-RoPE only private GPU K; drain DMA.

        The caller verifies token equality and sets the target prompt capacity.
        Source reader quotas/leases and directory release are P2 concerns.
        """
        self._ensure_open()
        torch = self._torch
        if len(source_kv) != self.model_config.num_layers:
            raise ValueError("material needs exactly one KV pair per model layer")
        source_length = len(source_kv[0].key)
        matches = validate_mappings(matches, source_length, self.max_tokens)
        expected = (source_length, self.model_config.num_kv_heads, self.model_config.head_dim)
        for pair in source_kv:
            for tensor in (pair.key, pair.value):
                if (
                    tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16
                    or tuple(tensor.shape) != expected or not tensor.is_contiguous()
                    or not tensor.is_pinned()
                ):
                    raise ValueError("material must be contiguous, pinned CPU BF16 layer KV")
        for mapping in matches:
            if mapping.source_start + mapping.length > self.model_config.rotary_config.max_position:
                raise ValueError("source RoPE position exceeds the model cache")
        started = time.perf_counter()
        if not matches:
            return {"copied_bytes": 0, "matched_tokens": 0, "mapping_count": 0,
                    "restore_wall_ms": 0.0, "restore_cuda_ms": 0.0,
                    "source_release_ready": True, "host_pack_wall_ms": 0.0,
                    "host_pack_bytes": 0, "host_staging_slots": 2}
        source_indices = torch.cat([
            torch.arange(
                mapping.source_start, mapping.source_start + mapping.length,
                dtype=torch.int64, device="cpu",
            )
            for mapping in matches
        ])
        target_indices = torch.cat([
            torch.arange(
                mapping.target_start, mapping.target_start + mapping.length,
                dtype=torch.int64, device="cpu",
            )
            for mapping in matches
        ]).to(self.device, non_blocking=True)
        source_positions = source_indices.to(self.device, non_blocking=True)
        tokens = len(source_indices)
        relocate = any(mapping.source_start != mapping.target_start for mapping in matches)
        gpu_key = self._restore_gpu_stage[0, :tokens]
        gpu_value = self._restore_gpu_stage[1, :tokens]
        begin, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self._inflight_sources = source_kv
        begin.record()
        host_pack_wall = 0.0
        try:
            for layer, pair in enumerate(source_kv):
                slot_index = layer % 2
                prior_copy = self._restore_slot_events[slot_index]
                if prior_copy is not None:
                    # This fences the host staging reader, not all model work.
                    # Never overwrite pinned bytes that a DMA may still read.
                    prior_copy.synchronize()
                host_key = self._restore_host_slots[slot_index, 0, :tokens]
                host_value = self._restore_host_slots[slot_index, 1, :tokens]
                pack_started = time.perf_counter()
                torch.index_select(pair.key, 0, source_indices, out=host_key)
                torch.index_select(pair.value, 0, source_indices, out=host_value)
                host_pack_wall += time.perf_counter() - pack_started
                gpu_key.copy_(host_key, non_blocking=True)
                gpu_value.copy_(host_value, non_blocking=True)
                copy_done = torch.cuda.Event()
                copy_done.record()
                self._restore_slot_events[slot_index] = copy_done

                cache = self.model.model.layers.op_list[layer].self_attn.attn.rotary._cos_sin_cache
                key = self.pool.k_cache(layer).flatten(0, 1)
                value = self.pool.v_cache(layer).flatten(0, 1)
                restored_key = (
                    rerotate_keys(
                        gpu_key, source_positions, target_indices, cache, check_positions=False
                    )
                    if relocate else gpu_key
                )
                key.index_copy_(0, target_indices, restored_key)
                value.index_copy_(0, target_indices, gpu_value)
            done.record()
            done.synchronize()
        except BaseException:
            # Keep strong source references if a CUDA failure prevents a fence;
            # close() will retry draining before releasing those references.
            try:
                self._stream.synchronize()
            except BaseException as drain_error:
                self.diagnostics["restore_drain_error"] = str(drain_error)
            else:
                self._inflight_sources = None
            raise
        self._inflight_sources = None
        nbytes = 2 * self.model_config.num_layers * tokens
        nbytes *= self.model_config.num_kv_heads * self.model_config.head_dim * 2
        return {
            "copied_bytes": nbytes, "matched_tokens": tokens, "mapping_count": len(matches),
            "restore_wall_ms": (time.perf_counter() - started) * 1000,
            "restore_cuda_ms": begin.elapsed_time(done), "source_release_ready": True,
            "host_pack_wall_ms": host_pack_wall * 1000,
            "host_pack_bytes": nbytes, "host_staging_slots": 2,
        }

    def close(self) -> None:
        if self._closed:
            return
        torch = self._torch
        drained = self._stream is None
        try:
            if self._stream is not None:
                self._stream.synchronize()
                drained = True
        finally:
            if self._owns_context and self._core._GLOBAL_CTX is self.ctx:
                self._core._GLOBAL_CTX = None
            if self._owns_tp and self._tp_module.try_get_tp_info() is self._owned_tp:
                self._tp_module._TP_INFO = None
            torch.cuda.set_device(self._previous_device)
            torch.cuda.set_stream(self._previous_stream)
            if drained:
                self._inflight_sources = None
                self._snapshot_inflight_hosts = None
                self._restore_host_slots = self._restore_gpu_stage = None
                self._restore_slot_events = [None, None]
                self.model = self.pool = self.ctx = None
                if self._private_rope_cache is not None:
                    self._private_rope_cache.cache_clear()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


__all__ = [
    "FragmentMapping", "OfflineRuntime", "estimate_runtime_bytes", "rerotate_keys",
    "validate_mappings", "validate_model_path",
]
