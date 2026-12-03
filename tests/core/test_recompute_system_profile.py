"""P5 diagnostic spans are opt-in, fenced and distinct from formal timing."""

from itertools import count
from types import SimpleNamespace

import pytest
import torch
from minisgl.recompute.profiling import StageProfiler
from minisgl.recompute.serving import recompute_workspace_bytes
from test_recompute_batch import fixture, plans, restore  # noqa: F401
from test_recompute_serving_batch import make_driver


class TimingEvent:
    def __init__(self):
        self.recorded = False

    def record(self):
        self.recorded = True

    def elapsed_time(self, other):
        assert self.recorded and other.recorded
        return 7.0


def forbidden(*args, **kwargs):
    raise AssertionError("disabled or incomplete profiling must not touch CUDA")


def test_disabled_profiler_has_no_events_clock_queries_or_synchronization():
    p = StageProfiler(event_factory=forbidden, clock=forbidden)
    p.start("early_layers")
    p.stop("early_layers")
    assert p.collect(SimpleNamespace(query=forbidden)) == {}
    assert not p.stages


def test_span_collection_waits_for_the_existing_tail_fence_and_keeps_units():
    p = StageProfiler(True, event_factory=TimingEvent, clock=iter((1.0, 1.003)).__next__)
    p.start("early_layers")
    p.stop("early_layers")
    with pytest.raises(RuntimeError, match="completed batch fence"):
        p.collect(SimpleNamespace(query=lambda: False))
    assert p.collect(SimpleNamespace(query=lambda: True)) == pytest.approx(
        {"gpu_early_layers_ms": 7, "cpu_early_layers_ms": 3})


def test_unfinished_and_nonfinite_profile_stages_cannot_be_reported():
    p = StageProfiler(True, event_factory=TimingEvent, clock=iter((1.0, float("nan"))).__next__)
    p.start("stage")
    with pytest.raises(RuntimeError, match="did not complete"):
        p.collect(SimpleNamespace(query=lambda: True))
    p.stop("stage")
    with pytest.raises(ValueError, match="finite"):
        p.collect(SimpleNamespace(query=lambda: True))


def test_workspace_rejects_profile_without_selective_recompute():
    with pytest.raises(ValueError, match="requires enabled"):
        recompute_workspace_bytes(SimpleNamespace(pd_enable_selective_recompute=False,
                                                 pd_recompute_profile=True))


def test_batch_executor_default_off_never_constructs_profile_events(fixture, monkeypatch):  # noqa: F811
    f = fixture
    restore(f)
    monkeypatch.setattr(torch.cuda, "Event", forbidden)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", forbidden)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", forbidden)
    result = f.executor.forward_batch(f.batch, plans(f))
    assert result.logits.shape == (2, 64) and f.executor.last_profile is None


def test_batch_executor_diagnostic_stages_do_not_change_logits(fixture, monkeypatch):  # noqa: F811
    f = fixture
    restore(f)
    expected = f.executor.forward_batch(f.batch, plans(f)).logits.clone()
    restore(f)
    p = StageProfiler(True, event_factory=TimingEvent, clock=lambda: next(ticks) / 1000)
    ticks = count()
    monkeypatch.setattr("minisgl.recompute.profiling.StageProfiler", lambda **kwargs: p)
    f.executor.profile = True
    actual = f.executor.forward_batch(f.batch, plans(f))
    torch.testing.assert_close(actual.logits, expected)
    assert [req.cached_len for req in f.batch.reqs] == [0, 0]
    timings = p.collect(SimpleNamespace(query=lambda: True))
    assert len(timings) == 12
    assert {key.removeprefix("gpu_").removesuffix("_ms") for key in timings if key.startswith("gpu_")} == {
        "dense_plan", "early_layers", "check_qkv", "score_select_write", "sparse_plan", "sparse_layers_head"}


def test_profile_collector_off_never_queries_cuda_peaks(monkeypatch):
    d, *_ = make_driver()
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", forbidden)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", forbidden)
    assert d.collect_profile(SimpleNamespace(query=forbidden)) == {"timings": {}, "metrics": {}}


def test_profile_peak_queries_are_after_fence_and_do_not_reset_global_counters(monkeypatch):
    d, scheduler, *_ = make_driver()
    d.profile = True
    scheduler.engine.ctx = SimpleNamespace(kv_cache=SimpleNamespace(device="cuda:0"))
    p = StageProfiler(True, event_factory=TimingEvent, clock=iter((1.0, 2.0)).__next__)
    p.start("stage")
    p.stop("stage")
    d.last_profile = p
    queries = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", forbidden)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: queries.append(dev) or 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev: queries.append(dev) or 456)
    with pytest.raises(RuntimeError, match="completed batch fence"):
        d.collect_profile(SimpleNamespace(query=lambda: False))
    assert not queries
    result = d.collect_profile(SimpleNamespace(query=lambda: True))
    assert queries == ["cuda:0", "cuda:0"]
    assert result["metrics"] == {"profile_enabled": 1, "gpu_lifetime_peak_allocated_bytes": 123,
                                  "gpu_lifetime_peak_reserved_bytes": 456}


def test_profile_parameter_defaults_off_and_reaches_worker_command():
    from minisgl.disagg import launcher
    from minisgl.engine.config import EngineConfig

    args, _ = launcher.parser().parse_known_args(["--model", "/existing/model"])
    assert not args.pd_recompute_profile
    assert EngineConfig.__dataclass_fields__["pd_recompute_profile"].default is False
    args.pd_enable_selective_recompute, args.pd_recompute_profile = True, True
    spec = SimpleNamespace(role="prefill", worker_id="p", control_port=1, data_port=2,
        host="127.0.0.1", dram_port=None, numa_id=0, host_id="host", cpu_numa_node=None,
        numa_node=None, gpu="0")
    command, _ = launcher.worker_command(spec, args, [])
    assert "--pd-recompute-profile" in command and "--pd-enable-selective-recompute" in command


def test_worker_cli_rejects_profile_without_feature_before_model_or_cuda_queries():
    from minisgl.server.args import parse_args

    with pytest.raises(SystemExit) as error:
        parse_args(["--model", "/does/not/exist", "--pd-recompute-profile"])
    assert error.value.code == 2


def test_service_attaches_shared_profile_only_after_batch_completion():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "disagg/test_recompute_batch_scheduler.py"
    spec = importlib.util.spec_from_file_location("p5_scheduler_test_helpers", path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    context, service = helpers.context, helpers.service

    first, second = context(1), context(2)
    s = service([first, second])

    def collect(event):
        assert ("fence",) in s.trace
        return {"timings": {"gpu_early_layers_ms": 3.0, "cpu_early_layers_ms": 2.0},
                "metrics": {"profile_enabled": 1}}

    s.s.recompute_driver = SimpleNamespace(collect_profile=collect)
    assert s._recompute_prefill()
    for ctx in (first, second):
        assert ctx.recompute_diagnostics["timings"]["gpu_early_layers_ms"] == 3
        assert ctx.recompute_diagnostics["metrics"]["profile_enabled"] == 1
        assert ctx.recompute_diagnostics["timings"]["ready_wait_ms"] >= 0
    assert first.recompute_diagnostics["metrics"]["batch_sequence"] == second.recompute_diagnostics["metrics"]["batch_sequence"]
