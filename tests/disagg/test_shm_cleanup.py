"""CPU fault injection for relay resources and their shared-history subclass."""

import ctypes
import errno
import mmap
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
from minisgl.disagg import shm_relay_pool as module
from minisgl.disagg.shared_dram_pool import SharedDramPool


@pytest.fixture(params=[module.SharedRelayPool, SharedDramPool])
def resources(request, monkeypatch):
    pool = object.__new__(request.param)
    regions = [mmap.mmap(-1, mmap.PAGESIZE) for _ in range(2)]
    addresses = [ctypes.addressof(ctypes.c_char.from_buffer(r)) for r in regions]
    names = [f"/minisgl_cleanup_{uuid4().hex}_{i}" for i in range(2)]
    pool.regions = dict(enumerate(regions))
    pool._registered = []
    pool._created = names.copy()
    pool.manifest = SimpleNamespace(segment_name=lambda n: names[n], registered_bytes=8192)
    state = SimpleNamespace(
        unregister=[], unlink=[], unregister_errors={}, unlink_errors={}, views=[]
    )

    def unregister(address):
        state.unregister.append(address)
        result = state.unregister_errors.get(address, 0)
        if isinstance(result, Exception):
            raise result
        return (result,)

    def unlink(name):
        name = name.decode()
        state.unlink.append(name)
        if name in state.unlink_errors:
            ctypes.set_errno(state.unlink_errors[name])
            return -1
        return 0

    runtime = SimpleNamespace(cudaHostUnregister=unregister)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(module, "_libc", lambda: SimpleNamespace(shm_unlink=unlink))
    try:
        yield pool, regions, addresses, names, state, runtime
    finally:
        state.unregister_errors.clear()
        state.unlink_errors.clear()
        for view in state.views:
            view.release()
        pool.close()


@pytest.mark.parametrize("failure", [7, RuntimeError("injected unregister exception")])
def test_unregister_failure_retains_only_its_mapping_and_does_not_short_circuit(resources, failure):
    pool, regions, addresses, names, state, _ = resources
    pool._registered = addresses.copy()
    state.unregister_errors[addresses[0]] = failure
    with pytest.raises(RuntimeError):
        pool.close()
    assert state.unregister == addresses
    assert pool._registered == [addresses[0]]
    assert not regions[0].closed and regions[1].closed
    assert pool.regions == {0: regions[0]}
    assert state.unlink == [names[1]]
    assert pool._created == [names[0]]
    state.unregister_errors.clear()
    pool.close()
    assert state.unregister == [*addresses, addresses[0]]
    assert state.unlink == [names[1], names[0]]
    assert not pool.regions and not pool._created and not pool._registered


def test_exported_buffer_failure_does_not_skip_other_mapping_or_unlink(resources):
    pool, regions, _, names, state, _ = resources
    held = memoryview(regions[0])
    state.views.append(held)
    with pytest.raises(BufferError):
        pool.close()
    assert not regions[0].closed and regions[1].closed
    assert state.unlink == [names[1]]
    assert pool.regions == {0: regions[0]} and pool._created == [names[0]]
    held.release()
    pool.close()
    pool.close()
    assert state.unlink == [names[1], names[0]]


def test_unlink_failure_does_not_skip_other_names_and_can_retry(resources):
    pool, regions, _, names, state, _ = resources
    state.unlink_errors[names[0]] = errno.EACCES
    with pytest.raises(OSError) as error:
        pool.close()
    assert error.value.errno == errno.EACCES
    assert all(r.closed for r in regions)
    assert state.unlink == names and pool._created == [names[0]]
    state.unlink_errors.clear()
    pool.close()
    assert state.unlink == [*names, names[0]]


def test_registration_rollback_preserves_registration_root_cause(resources):
    pool, regions, addresses, names, state, runtime = resources
    registration_error = RuntimeError("injected registration root cause")
    calls = []

    def register(address, size, flags):
        calls.append(address)
        if len(calls) == 2:
            raise registration_error
        return (0,)

    runtime.cudaHostRegister = register
    state.unregister_errors[addresses[0]] = 9
    with pytest.raises(RuntimeError, match="cudaHostRegister failed") as error:
        pool.register_cuda()
    assert error.value.__cause__ is registration_error
    assert "rollback" in str(error.value)
    assert pool._registered == [addresses[0]]
    assert not regions[0].closed and not regions[1].closed
    with pytest.raises(RuntimeError):
        pool.close()
    assert not regions[0].closed and regions[1].closed
    assert state.unlink == [names[1]]


def test_first_cleanup_error_survives_a_later_independent_buffer_error(resources):
    pool, regions, addresses, names, state, _ = resources
    pool._registered = addresses.copy()
    first = RuntimeError("first unregister failure")
    state.unregister_errors[addresses[0]] = first
    state.views.append(memoryview(regions[1]))
    with pytest.raises(RuntimeError) as error:
        pool.close()
    assert error.value is first
    assert state.unregister == addresses
    assert not any(r.closed for r in regions)
    assert pool._created == names and not state.unlink
