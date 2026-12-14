"""NUMA ABI and restricted-cpuset contracts; no native binding privileges needed."""

import ctypes
import errno
import mmap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from minisgl.disagg import numa


@pytest.mark.parametrize("node", [0, 7, 63, 64, 127, 128])
def test_memory_bindings_preserve_selected_bit_at_kernel_abi_boundary(monkeypatch, node):
    lib = SimpleNamespace(mbind=Mock(return_value=0), set_mempolicy=Mock(return_value=0))
    monkeypatch.setattr(numa, "_numa_lib", lambda: lib)
    numa.bind_memory(0x123456789000, mmap.PAGESIZE, node)
    numa.bind_memory_policy(node)

    for mask, maxnode in (
        lib.mbind.call_args.args[3:5],
        lib.set_mempolicy.call_args.args[1:3],
    ):
        # The kernel consumes maxnode - 1 bits, unlike the man-page wording.
        word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
        bitmap = sum(word << (i * word_bits) for i, word in enumerate(mask))
        consumed = bitmap & ((1 << (maxnode - 1)) - 1)
        assert consumed == 1 << node
        assert maxnode - 1 <= ctypes.sizeof(mask) * 8
    assert lib.mbind.restype is ctypes.c_long
    assert lib.set_mempolicy.restype is ctypes.c_long


@pytest.mark.parametrize("operation", ["mbind", "set_mempolicy"])
def test_memory_binding_errors_are_explicit(monkeypatch, operation):
    def denied(*args):
        ctypes.set_errno(errno.EPERM)
        return -1

    lib = SimpleNamespace(**{operation: Mock(side_effect=denied)})
    monkeypatch.setattr(numa, "_numa_lib", lambda: lib)
    with pytest.raises(OSError, match=operation) as error:
        if operation == "mbind":
            numa.bind_memory(0x1000, mmap.PAGESIZE, 3)
        else:
            numa.bind_memory_policy(3)
    assert error.value.errno == errno.EPERM


@pytest.mark.parametrize("cpu_node,expected_cpu", [(None, 3), (0, 0)])
def test_worker_cpu_override_does_not_change_memory_node(monkeypatch, cpu_node, expected_cpu):
    cpu, policy = Mock(), Mock()
    monkeypatch.setattr(numa, "bind_cpu", cpu)
    monkeypatch.setattr(numa, "bind_memory_policy", policy)
    numa.bind_worker(3, cpu_node=cpu_node)
    cpu.assert_called_once_with(expected_cpu)
    policy.assert_called_once_with(3)


@pytest.mark.parametrize("local_cpus", [set(), {32, 33}])
def test_only_initializer_can_borrow_permitted_cpus(monkeypatch, local_cpus):
    allowed = {5, 6, 7, 32, 33}
    affinity = Mock()
    monkeypatch.setattr(numa, "node_cpus", lambda _: local_cpus)
    monkeypatch.setattr(numa.os, "sched_getaffinity", lambda _: allowed)
    monkeypatch.setattr(numa.os, "sched_setaffinity", affinity)
    if not local_cpus:
        with pytest.raises(RuntimeError, match="no CPU available"):
            numa.bind_cpu(3)
        affinity.assert_not_called()
    numa.bind_cpu(3, allow_fallback=True)
    affinity.assert_called_once_with(0, local_cpus or allowed)


def test_memory_only_node_has_empty_cpu_inventory(monkeypatch):
    monkeypatch.setattr(numa.Path, "read_text", lambda _: "\n")
    assert numa.node_cpus(3) == set()


def test_residency_requires_all_pages_on_requested_node(tmp_path):
    path = tmp_path / "numa_maps"
    path.write_text("1000 bind:3 file=/example dirty=2 N3=2 kernelpagesize_kB=4\n")
    assert numa.verify_memory_residency(0x1000, 2 * mmap.PAGESIZE, 3, numa_maps=path) == {3: 2}


def test_residency_waits_for_complete_snapshot_without_accepting_partial_pages(monkeypatch):
    snapshots = iter(["1000 bind:3 N3=1\n", "1000 bind:3 N3=2\n"])
    path = SimpleNamespace(read_text=lambda: next(snapshots))
    monkeypatch.setattr(numa.time, "sleep", lambda _: None)
    assert numa.verify_memory_residency(0x1000, 2 * mmap.PAGESIZE, 3, numa_maps=path) == {3: 2}


@pytest.mark.parametrize("entry", ["", "2000 N3=2", "1000 N4=2", "1000 N3=1", "1000 N3=1 N4=1"])
def test_residency_rejects_missing_partial_or_remote_pages(tmp_path, entry):
    path = tmp_path / "numa_maps"
    path.write_text(entry + "\n")
    with pytest.raises(RuntimeError, match="residency check failed"):
        numa.verify_memory_residency(0x1000, 2 * mmap.PAGESIZE, 3, numa_maps=path)
