"""P2 directory extensions are versioned independently of P/D descriptors."""

from types import SimpleNamespace

import pytest
from minisgl.disagg.fragment_protocol import fragment_rpc


def message(op="fragment_reads_done", **fields):
    return {"op": op, "seq": 1, "fragment_version": 1, **fields}


@pytest.mark.parametrize("change", [{"fragment_version": 2}, {"fragment_version": True},
                                    {"unexpected": 1}, {"drained": "yes"}])
def test_invalid_extension_is_rejected_before_mutation(change):
    calls = []
    directory = SimpleNamespace(finish_fragment_reads=lambda *a, **k: calls.append((a, k)))
    msg = message(grant_id="a" * 32, drained=True)
    msg.update(change)
    with pytest.raises(ValueError):
        fragment_rpc(directory, "p", msg)
    assert not calls


def test_source_release_uses_authenticated_owner_and_explicit_barrier():
    calls = []
    directory = SimpleNamespace(
        finish_fragment_reads=lambda *a, **k: calls.append((a, k)) or True
    )
    assert fragment_rpc(directory, "authenticated-p", message(grant_id="a" * 32, drained=True))
    assert calls == [(("a" * 32, "authenticated-p"), {"drained": True})]


@pytest.mark.parametrize("tokens", [[], [True], [-1], [2**31], [0] * 8193, "tokens"])
def test_lookup_token_bounds_before_directory_work(tokens):
    directory = SimpleNamespace(lookup_fragments=lambda *a, **k: pytest.fail("invalid input"))
    with pytest.raises(ValueError):
        fragment_rpc(directory, "p", message("fragment_lookup", tokens=tokens,
                     domain_id="b" * 64, exact_prefix_length=0, preferred_numa_id=0))


def test_missing_fields_and_unknown_operations_are_rejected():
    with pytest.raises(ValueError):
        fragment_rpc(object(), "p", message())
    with pytest.raises(ValueError):
        fragment_rpc(object(), "p", message("unknown"))
