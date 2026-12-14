"""Layer DMA/scatter geometry, one-layer lookahead and source-fence ownership."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from minisgl.disagg.fragment_copy import FragmentReadRelease
from minisgl.disagg.pool_handoff_copy import PoolCopyTask
from minisgl.disagg.recompute_pipeline import LayeredKVRestore
from minisgl.disagg.shared_dram_pool import READY
from minisgl.disagg.transfer import TransferBackendUnavailable
from minisgl.recompute.runtime import rerotate_keys
from test_pool_handoff_copy import copies, finish_in_two_calls  # noqa: F401


@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize("shift", [0, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_layer_restore_preserves_mapping_source_bytes_and_rotary_positions(copies, fragmented, shift, dtype):  # noqa: F811
    c, items = copies(256, fragmented=fragmented, dtype=dtype, batch_pages=7)
    original = c.s.engine.kv_cache._kv_buffer.clone()
    finish_in_two_calls(PoolCopyTask(c, 0, items, write=True))
    for page, _, _ in items:
        c.pool.shared.set_header(page.numa_id, page.slot_id, page.generation, READY)
    source_bytes = {n: bytes(region) for n, region in c.pool.shared.regions.items()}
    angles = torch.arange(512, dtype=torch.float32)[:, None] * torch.tensor([.1, .01])
    cache = torch.cat((angles.cos(), angles.sin()), dim=1)
    layer = NS(self_attn=NS(attn=NS(rotary=NS(_cos_sin_cache=cache))))
    c.s.engine.model = NS(model=NS(layers=NS(op_list=[layer] * 3)))
    c.s.engine.stream = None
    ctx = NS(req=NS(table_idx=0), recompute_plan=NS(check_layer=1),
             fragment_items=tuple((p, start + shift, valid) for p, start, valid in items),
             fragment_matches=[NS(source_start=0, target_start=shift, length=256)])
    c.s.engine.kv_cache._kv_buffer.zero_()
    available = len(c.free["read"])
    task = LayeredKVRestore(c, [ctx])
    assert not task.query() and len(c.free["read"]) == available - 1
    source_slots = c.s.engine.page_table[0, :256].long()
    target_slots = c.s.engine.page_table[0, shift:shift + 256].long()
    for layer_id in range(3):
        task.before_layer(layer_id)
        assert set(task.ready) == set(range(1, min(layer_id + 2, 3)))
        if layer_id >= 1:
            want = original[:, layer_id].flatten(1, 2).index_select(1, source_slots)
            if shift:
                want[0] = rerotate_keys(want[0], torch.arange(256), torch.arange(256) + shift,
                                        cache, check_positions=False)
            actual = c.s.engine.kv_cache._kv_buffer[:, layer_id].flatten(1, 2).index_select(1, target_slots)
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
        task.after_layer(layer_id)
    assert not c.s.engine.kv_cache._kv_buffer[:, 0].any()
    assert task.query() and task.done and len(c.free["read"]) == available
    task.progress()
    task.cancel()
    assert len(c.free["read"]) == available
    assert source_bytes == {n: bytes(region) for n, region in c.pool.shared.regions.items()}
    assert task.collect_profile()["metrics"]["kv_loaded_layers"] == 2


@pytest.mark.parametrize("broken", [False, True])
def test_partial_failure_retains_staging_and_source_grant_until_fence(copies, monkeypatch, broken):  # noqa: F811
    c, _ = copies(16)
    ctx = NS(recompute_plan=NS(check_layer=1))
    task = LayeredKVRestore(c, [ctx])
    calls = []
    fence = NS(ready=False)

    def query():
        if broken:
            raise RuntimeError("unknown copy completion")
        return fence.ready

    c.cuda = True
    c.restore_stream = object()
    task.completion = NS(query=query)
    monkeypatch.setattr(task, "_stream", nullcontext)
    monkeypatch.setattr(c, "_record", lambda *args: None)
    release = FragmentReadRelease(NS(finish_fragment_reads=lambda *a, **k: calls.append(a) or True),
                                   "source-grant", task, resources=(task,))
    assert not release.poll()  # An unrecorded fence cannot release a grant.
    task.cancel()
    if broken:
        with pytest.raises(TransferBackendUnavailable, match="completion"):
            release.poll()
        assert len(c.free["read"]) == c.config.staging_slots - 1 and not calls
    else:
        assert not release.poll() and not calls
        fence.ready = True
        assert release.close(timeout=2) and len(calls) == 1
        assert len(c.free["read"]) == c.config.staging_slots
        task.progress()
        assert len(c.free["read"]) == c.config.staging_slots
