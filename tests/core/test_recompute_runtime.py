"""CPU contracts for local-only P1 runtime and private KV relocation."""

from __future__ import annotations

import gc
import json
import weakref
from types import SimpleNamespace

import pytest
import torch

from minisgl.recompute.runtime import (
    FragmentMapping,
    OfflineRuntime,
    estimate_runtime_bytes,
    rerotate_keys,
    validate_mappings,
    validate_model_path,
)


def rope_cache(length=1024, dim=8):
    positions = torch.arange(length, dtype=torch.float32)
    frequency = 10000 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    angles = positions[:, None] * frequency
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def explicit_rotate(keys, positions, cache):
    half = keys.shape[-1] // 2
    rows = cache[positions]
    cosine, sine = rows[:, :half, None].transpose(1, 2), rows[:, half:, None].transpose(1, 2)
    left, right = keys.float().chunk(2, dim=-1)
    return torch.cat((left * cosine - right * sine, right * cosine + left * sine), -1)


def test_rerotation_maps_source_to_target_and_keeps_source_read_only():
    generator = torch.Generator().manual_seed(23)
    raw = torch.randn(16, 2, 8, generator=generator)
    cache = rope_cache()
    source_positions, target_positions = torch.arange(16, 32), torch.arange(256, 272)
    source = explicit_rotate(raw, source_positions, cache)
    snapshot = source.clone()
    expected = explicit_rotate(raw, target_positions, cache)
    actual = rerotate_keys(source, source_positions, target_positions, cache)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert torch.equal(source, snapshot)
    assert source.data_ptr() != actual.data_ptr()


def test_rerotation_roundtrip_and_same_position_do_not_alias():
    generator = torch.Generator().manual_seed(24)
    keys = torch.randn(32, 2, 8, generator=generator)
    cache = rope_cache()
    old, new = torch.arange(32), torch.arange(512, 544)
    relocated = rerotate_keys(keys, old, new, cache)
    back = rerotate_keys(relocated, new, old, cache)
    torch.testing.assert_close(back, keys, rtol=1e-5, atol=1e-6)
    identity = rerotate_keys(keys, old, old, cache)
    assert torch.equal(identity, keys)
    assert identity.data_ptr() != keys.data_ptr()


@pytest.mark.parametrize(
    "positions",
    [torch.tensor([-1, 1]), torch.tensor([0, 1024]), torch.tensor([0.0, 1.0]), torch.tensor([0])],
)
def test_rerotation_rejects_invalid_position_vectors(positions):
    keys = torch.zeros(2, 2, 8)
    with pytest.raises(ValueError):
        rerotate_keys(keys, positions, torch.arange(2), rope_cache())


def test_mapping_allows_page_aligned_target_shift_and_repeated_source():
    mappings = [FragmentMapping(0, 16, 256), FragmentMapping(0, 288, 256)]
    assert tuple(validate_mappings(mappings, 256, 544)) == tuple(mappings)


@pytest.mark.parametrize(
    "mappings,source_length,target_length",
    [
        ([(1, 16, 256)], 512, 512),
        ([(16, 0, 256)], 512, 512),
        ([(0, 15, 256)], 512, 512),
        ([(0, 17, 256)], 512, 512),
        ([(0, 16, 16)], 512, 512),
        ([(0, 16, 0)], 512, 512),
        ([(0, 16, 256)], 128, 512),
        ([(0, 16, 256)], 512, 256),
        ([(0, 0, 256), (0, 16, 256)], 512, 512),
    ],
)
def test_invalid_mapping_is_rejected(mappings, source_length, target_length):
    with pytest.raises(ValueError):
        validate_mappings([FragmentMapping(*m) for m in mappings], source_length, target_length)


def test_model_path_requires_local_config_and_weights(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_model_path("Qwen/Qwen3-8B")
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_model_path(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_model_path(str(tmp_path))
    (tmp_path / "model.safetensors").write_bytes(b"test fixture, not model weights")
    assert validate_model_path(str(tmp_path)) == tmp_path.resolve()


def test_memory_budget_grows_with_tokens_and_includes_reserve():
    common = dict(num_layers=36, num_kv_heads=8, head_dim=128, reserve_bytes=1024)
    small = estimate_runtime_bytes(max_tokens=512, **common)
    big = estimate_runtime_bytes(max_tokens=513, **common)
    assert small["reserve_bytes"] == 1024
    assert big["required_after_weights_bytes"] > small["required_after_weights_bytes"]
    assert small["required_after_weights_bytes"] > small["kv_bytes"] + 1024
    # 36 layers, 2 tensors, 8 heads, 128 dims, BF16 = 144 KiB per token.
    assert small["kv_bytes"] >= 512 * 144 * 1024


def test_snapshot_destination_survives_failed_dma_fences_until_successful_drain():
    # CPU memory/fake events check ownership when CUDA cannot establish a
    # completion fence. They do not validate actual CUDA DMA execution.
    hosts = []

    def host_empty(shape, *, dtype, device, pin_memory):
        assert device == "cpu" and pin_memory
        host = torch.empty(shape, dtype=dtype)
        hosts.append(weakref.ref(host))
        return host

    class Event:
        def record(self):
            pass

        def synchronize(self):
            raise RuntimeError("event fence failed")

    class Stream:
        failing = True

        def synchronize(self):
            if self.failing:
                raise RuntimeError("stream fence failed")

    stream = Stream()
    cuda = SimpleNamespace(
        current_stream=lambda device: stream, Event=Event,
        set_device=lambda device: None, set_stream=lambda stream: None,
    )
    runtime = OfflineRuntime.__new__(OfflineRuntime)
    runtime._torch = SimpleNamespace(empty=host_empty, cuda=cuda)
    runtime._closed = False
    runtime._owns_context = runtime._owns_tp = False
    runtime._stream = stream
    runtime._previous_device = 0
    runtime._previous_stream = stream
    runtime._private_rope_cache = None
    runtime._inflight_sources = None
    runtime._snapshot_inflight_hosts = None
    runtime.diagnostics = {}
    runtime.model = object()
    runtime.ctx = object()
    runtime.device = torch.device("cpu")
    runtime.max_tokens = 32
    runtime.model_config = SimpleNamespace(num_layers=2)
    keys = [torch.randn(2, 16, 2, 4) for _ in range(2)]
    values = [torch.randn_like(k) for k in keys]
    runtime.pool = SimpleNamespace(
        k_cache=lambda layer: keys[layer], v_cache=lambda layer: values[layer]
    )

    def attempt_snapshot_without_retaining_exception():
        try:
            runtime.snapshot_kv(32)
        except RuntimeError as error:
            assert str(error) == "event fence failed"
            return
        pytest.fail("the failed event fence must propagate")

    attempt_snapshot_without_retaining_exception()
    gc.collect()
    assert len(hosts) == 4
    assert all(ref() is not None for ref in hosts)
    with pytest.raises(RuntimeError, match="previous transfer"):
        runtime._ensure_open()
    stream.failing = False
    runtime.close()
    gc.collect()
    assert all(ref() is None for ref in hosts)


def test_restore_source_survives_failed_dma_fences_until_successful_drain(monkeypatch):
    # Model asynchronous ownership with CPU tensors and deliberately failing
    # fake fences; no real CUDA or pinned-memory behavior is claimed here.
    references = []

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def synchronize(self):
            raise RuntimeError("event fence failed")

    class Stream:
        failing = True

        def synchronize(self):
            if self.failing:
                raise RuntimeError("stream fence failed")

    stream = Stream()
    cuda = SimpleNamespace(
        current_stream=lambda device: stream, Event=Event,
        set_device=lambda device: None, set_stream=lambda stream: None,
    )
    runtime = OfflineRuntime.__new__(OfflineRuntime)
    runtime._torch = SimpleNamespace(
        cuda=cuda, arange=torch.arange, cat=torch.cat, index_select=torch.index_select,
        int64=torch.int64, bfloat16=torch.bfloat16,
    )
    runtime._closed = False
    runtime._owns_context = runtime._owns_tp = False
    runtime._stream = stream
    runtime._previous_device = 0
    runtime._previous_stream = stream
    runtime._private_rope_cache = None
    runtime._inflight_sources = runtime._snapshot_inflight_hosts = None
    runtime.diagnostics = {}
    runtime.ctx = object()
    runtime.device = torch.device("cpu")
    runtime.max_tokens = 512
    runtime._restore_host_slots = torch.empty((2, 2, 512, 2, 8), dtype=torch.bfloat16)
    runtime._restore_gpu_stage = torch.empty((2, 512, 2, 8), dtype=torch.bfloat16)
    runtime._restore_slot_events = [None, None]
    runtime.model_config = SimpleNamespace(
        num_layers=1, num_kv_heads=2, head_dim=8,
        rotary_config=SimpleNamespace(max_position=512),
    )
    key = torch.zeros(32, 16, 2, 8, dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    runtime.pool = SimpleNamespace(k_cache=lambda layer: key, v_cache=lambda layer: value)
    runtime.model = SimpleNamespace(model=SimpleNamespace(layers=SimpleNamespace(op_list=[
        SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(
            rotary=SimpleNamespace(_cos_sin_cache=rope_cache(length=512))
        )))
    ])))
    # Pinning allocation requires CUDA; only validation is substituted for
    # this ownership test, while restore/re-RoPE executes its actual code.
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor: True)

    def attempt_restore_without_retaining_exception():
        from minisgl.recompute.types import LayerKV

        source = (LayerKV(
            torch.randn(256, 2, 8, dtype=torch.bfloat16),
            torch.randn(256, 2, 8, dtype=torch.bfloat16),
        ),)
        references.extend(weakref.ref(tensor) for tensor in (source[0].key, source[0].value))
        try:
            runtime.restore_material(source, [FragmentMapping(0, 16, 256)])
        except RuntimeError as error:
            assert str(error) == "event fence failed"
            return
        pytest.fail("the failed event fence must propagate")

    attempt_restore_without_retaining_exception()
    gc.collect()
    assert all(ref() is not None for ref in references)
    with pytest.raises(RuntimeError, match="previous transfer"):
        runtime._ensure_open()
    stream.failing = False
    runtime.close()
    gc.collect()
    assert all(ref() is None for ref in references)


def test_batched_restore_preserves_misses_and_fences_host_slot_reuse(monkeypatch):
    from minisgl.recompute.types import LayerKV

    log, events = [], []

    class Event:
        def __init__(self, **kwargs):
            self.index = len(events)
            events.append(self)

        def record(self):
            log.append(("record", self.index))

        def synchronize(self):
            log.append(("fence", self.index))

        def elapsed_time(self, end):
            return 0.1

    stream = SimpleNamespace(synchronize=lambda: log.append(("stream_fence",)))

    def pack(source, dim, indices, *, out):
        log.append(("pack", len(log)))
        return torch.index_select(source, dim, indices, out=out)

    class TorchFacade:
        cuda = SimpleNamespace(current_stream=lambda device: stream, Event=Event)
        index_select = staticmethod(pack)

        def __getattr__(self, name):
            return getattr(torch, name)

    runtime = OfflineRuntime.__new__(OfflineRuntime)
    runtime._torch = TorchFacade()
    runtime._closed = False
    runtime._stream = stream
    runtime._inflight_sources = runtime._snapshot_inflight_hosts = None
    runtime.diagnostics = {}
    runtime.ctx = object()
    runtime.device = torch.device("cpu")
    runtime.max_tokens = 544
    runtime.model_config = SimpleNamespace(
        num_layers=4, num_kv_heads=2, head_dim=8,
        rotary_config=SimpleNamespace(max_position=544),
    )
    cache = rope_cache(length=544)
    runtime.model = SimpleNamespace(model=SimpleNamespace(layers=SimpleNamespace(op_list=[
        SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(
            rotary=SimpleNamespace(_cos_sin_cache=cache)
        ))) for _ in range(4)
    ])))
    keys = [torch.full((34, 16, 2, 8), -9.0, dtype=torch.bfloat16) for _ in range(4)]
    values = [torch.full_like(key, -13.0) for key in keys]
    runtime.pool = SimpleNamespace(
        k_cache=lambda layer: keys[layer], v_cache=lambda layer: values[layer]
    )
    runtime._restore_host_slots = torch.empty((2, 2, 544, 2, 8), dtype=torch.bfloat16)
    runtime._restore_gpu_stage = torch.empty((2, 544, 2, 8), dtype=torch.bfloat16)
    runtime._restore_slot_events = [None, None]
    generator = torch.Generator().manual_seed(59)
    raw_keys = [torch.randn(256, 2, 8, generator=generator) for _ in range(4)]
    source = tuple(LayerKV(
        explicit_rotate(raw, torch.arange(256), cache).to(torch.bfloat16),
        torch.randn(256, 2, 8, generator=generator).to(torch.bfloat16),
    ) for raw in raw_keys)
    before = tuple(LayerKV(pair.key.clone(), pair.value.clone()) for pair in source)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor: True)
    result = runtime.restore_material(
        source, [FragmentMapping(0, 16, 256), FragmentMapping(0, 288, 256)]
    )
    assert result["copied_bytes"] == 2 * 4 * 512 * 2 * 8 * 2
    assert result["host_pack_bytes"] == result["copied_bytes"]
    assert result["matched_tokens"] == 512
    assert result["host_staging_slots"] == 2
    assert result["source_release_ready"] is True
    assert runtime._inflight_sources is None
    for layer in range(4):
        key, value = keys[layer].flatten(0, 1), values[layer].flatten(0, 1)
        for target in (16, 288):
            expected = explicit_rotate(raw_keys[layer], torch.arange(target, target + 256), cache)
            torch.testing.assert_close(
                key[target:target + 256].float(), expected, rtol=0.02, atol=0.02
            )
            assert torch.equal(value[target:target + 256], source[layer].value)
        assert torch.all(key[:16] == -9)
        assert torch.all(key[272:288] == -9)
        assert torch.all(value[:16] == -13)
        assert torch.all(value[272:288] == -13)
        assert torch.equal(source[layer].key, before[layer].key)
        assert torch.equal(source[layer].value, before[layer].value)
    pack_indices = [i for i, event in enumerate(log) if event[0] == "pack"]
    assert len(pack_indices) == 8
    # Events 0/1 are begin/done; events 2/3 protect slots 0/1. A host slot
    # must be fenced before its third/fourth layer pack can overwrite it.
    assert log.index(("fence", 2)) < pack_indices[4]
    assert log.index(("fence", 3)) < pack_indices[6]
    assert log[-1] == ("fence", 1)
