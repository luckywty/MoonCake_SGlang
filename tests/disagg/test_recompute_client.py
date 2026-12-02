"""Explicit recompute requests validate policy and negotiate before Prefill."""

from dataclasses import replace
from threading import BoundedSemaphore
from uuid import uuid4

import pytest
from minisgl.disagg.recompute_protocol import RecomputeRequestPolicy, recompute_policy


@pytest.mark.parametrize("change", [
    {"ratio": 0}, {"ratio": 1.1}, {"ratio": True}, {"ratio": float("nan")},
    {"check_layer": 0}, {"check_layer": True}, {"policy_version": 2},
    {"policy_version": True}, {"min_hit_tokens": 255}, {"min_hit_tokens": 8193},
])
def test_policy_rejects_invalid_values_before_any_transport(change):
    with pytest.raises(ValueError):
        replace(RecomputeRequestPolicy(), **change)


def test_policy_is_explicit_and_cannot_claim_exactness():
    policy = RecomputeRequestPolicy()
    assert recompute_policy(None) is None
    assert recompute_policy(policy) == policy
    assert recompute_policy(policy.to_object()) == policy
    with pytest.raises(ValueError):
        recompute_policy({**policy.to_object(), "cache_policy": "EXACT"})
    with pytest.raises(ValueError):
        recompute_policy({"ratio": 0.15})
    with pytest.raises(ValueError):
        recompute_policy(True)


class ScriptedChannel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.sent = []

    def send(self, message):
        self.sent.append(message)

    def receive(self):
        return next(self.replies)


def stream_setup(tmp_path, *, version=2, directory_enabled=True):
    from minisgl.disagg.control import StartRequest
    from minisgl.disagg.pool_handoff_protocol import HandoffCapabilities, HandoffDescriptor
    from minisgl.disagg.prefix_hash import PrefixHashSpec
    from minisgl.disagg.protocol import KVLayout
    from minisgl.disagg.shared_dram_pool import SharedDramManifest, SharedPage

    request = StartRequest(str(uuid4()), 0, tuple(range(256)), 1, True)
    layout = KVLayout("a" * 64, "bfloat16", 2, 1, 4, 16)
    spec = PrefixHashSpec.from_layout(layout.__dict__)
    manifest = SharedDramManifest("client", "host", 512, 16, "default", {0: 32}, {"p": 0},
                                  str(tmp_path / "unused.sock"), "a" * 32)
    path = tmp_path / "manifest.json"
    path.write_text(manifest.to_json())
    identity = {"manifest": str(path), "host_id": "host", "pool": "client", "spec": spec.manifest}
    descriptor = HandoffDescriptor(
        request, layout, 42, None,
        tuple(SharedPage(f"{i + 1:064x}", 0, i, 1) for i in range(16)),
        None, 0, "b" * 32, "host", "client", spec.domain_id, {},
    ).to_object()
    if version == 2:
        descriptor.update(version=2, cache_policy="REQUEST_ONLY", page_kinds=["REQUEST_TEMP"] * 16,
                          recompute_policy_version=1, diagnostics={"version": 1})
    p = ScriptedChannel([{"status": "pool_handoff", "descriptor": descriptor},
                         {"status": "retired", "transfer_id": request.transfer_id}])

    class Directory:
        def __init__(self):
            self.calls = []

        def call(self, op, **fields):
            self.calls.append((op, fields))
            if op == "handoff_capabilities":
                return HandoffCapabilities.for_recompute(directory_enabled).to_object()
            return True

    return request, p, identity, Directory(), HandoffCapabilities.for_recompute(True).to_object()


def run_stream(setup, *, policy=RecomputeRequestPolicy(), p_caps=True, d_caps=True):
    from minisgl.disagg.pool_handoff_client import stream_shared_pool

    request, p, identity, directory, caps = setup
    return stream_shared_pool(
        request, p, identity, lambda *_: pytest.fail("one token needs no D admission"),
        timeout=1, queue_timeout=1, backoff=0.001, queue_slots=BoundedSemaphore(1),
        directory=directory, recompute_policy=policy,
        prefill_capabilities=caps if p_caps else None, decode_capabilities=caps if d_caps else None,
    )


@pytest.mark.parametrize("p_caps,d_caps", [(False, True), (True, False)])
def test_missing_peer_capability_rejects_before_prefill(tmp_path, p_caps, d_caps):
    setup = stream_setup(tmp_path)
    with pytest.raises(ValueError):
        list(run_stream(setup, p_caps=p_caps, d_caps=d_caps))
    assert setup[1].sent == []
    assert setup[3].calls == []


def test_disabled_directory_rejects_before_prefill_or_adoption(tmp_path):
    setup = stream_setup(tmp_path, directory_enabled=False)
    with pytest.raises(ValueError):
        list(run_stream(setup))
    assert setup[1].sent == []
    assert [op for op, _ in setup[3].calls] == ["handoff_capabilities"]


@pytest.mark.parametrize("version", [1, 2])
def test_negotiated_request_accepts_v2_or_explicit_accurate_fallback(tmp_path, version):
    setup = stream_setup(tmp_path, version=version)
    assert list(run_stream(setup)) == [42]
    assert setup[1].sent[0] == {
        "op": "prefill_to_shared_pool_recompute_v1", "request": setup[0].to_object(),
        "policy": RecomputeRequestPolicy().to_object(),
    }
    assert [op for op, _ in setup[3].calls] == [
        "handoff_capabilities", "handoff_adopt", "handoff_release",
    ]


def test_default_request_remains_v1_and_performs_no_new_negotiation(tmp_path):
    setup = stream_setup(tmp_path, version=1)
    assert list(run_stream(setup, policy=None, p_caps=False, d_caps=False)) == [42]
    assert setup[1].sent[0] == {"op": "prefill_to_shared_pool", "request": setup[0].to_object()}
    assert [op for op, _ in setup[3].calls] == ["handoff_adopt", "handoff_release"]


def test_default_request_rejects_unsolicited_v2(tmp_path):
    setup = stream_setup(tmp_path)
    with pytest.raises(ValueError, match="unsolicited"):
        list(run_stream(setup, policy=None, p_caps=False, d_caps=False))
    assert all(op != "handoff_adopt" for op, _ in setup[3].calls)


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_only_sends_policy_when_explicitly_requested(monkeypatch, capsys, enabled):
    from minisgl.disagg import client as module

    calls = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, tokens, count, **kwargs):
            calls.append((tokens, count, kwargs))
            return [42]

        def close(self):
            calls.append("closed")

    argv = ["client", "--prefill", "localhost:4001", "--decode", "localhost:4002",
            "--input-ids", "[1,2,3]", "--max-tokens", "1", "--ignore-eos"]
    if enabled:
        argv += ["--recompute-ratio", "0.3", "--recompute-check-layer", "2",
                 "--recompute-min-hit-tokens", "512"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(module, "PDClient", Client)
    module.main()
    expected = {"ignore_eos": True}
    if enabled:
        expected["recompute_policy"] = RecomputeRequestPolicy(0.3, 2, 512)
    assert calls == [([1, 2, 3], 1, expected), "closed"]
    assert '"token_ids": [42]' in capsys.readouterr().out


def test_cli_rejects_invalid_policy_before_creating_any_client(monkeypatch):
    from minisgl.disagg import client as module

    monkeypatch.setattr("sys.argv", ["client", "--prefill", "localhost:4001", "--decode",
                        "localhost:4002", "--input-ids", "[1]", "--recompute-ratio", "0"])
    monkeypatch.setattr(module, "PDClient", lambda *a, **k: pytest.fail("invalid policy"))
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
