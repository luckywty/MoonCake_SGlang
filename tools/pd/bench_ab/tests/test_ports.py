"""Real local TCP lifecycle checks; no model, GPU, ss or external services."""

import errno
import os
import socket
from types import SimpleNamespace

import pytest
import server_runner


def listener(host="127.0.0.1"):
    result = socket.socket()
    try:
        result.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        result.bind((host, 0))
        result.listen(1)
        return result
    except BaseException:
        result.close()
        raise


def test_switch_probe_accepts_server_time_wait_and_releases_its_socket(monkeypatch):
    with listener() as previous:
        port = previous.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            peer, _ = previous.accept()
            with peer:
                peer.settimeout(2)
                # The old server actively closes, then the peer acknowledges and closes.
                peer.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b""
                client.shutdown(socket.SHUT_WR)
                assert peer.recv(1) == b""

    # Verify this is a genuine TIME_WAIT conflict for a bare bind, not an empty port.
    with socket.socket() as bare:
        with pytest.raises(OSError) as error:
            bare.bind(("127.0.0.1", port))
        assert error.value.errno == errno.EADDRINUSE
    monkeypatch.setattr(server_runner, "benchmark_ports", lambda *args: [port])
    server_runner.check_ports(SimpleNamespace(), "b")
    server_runner.check_ports(SimpleNamespace(), "a")
    with socket.socket() as following:
        following.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        following.bind(("127.0.0.1", port))
        following.listen(1)


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_probe_still_rejects_live_listener_with_port_state_and_owner(monkeypatch, host):
    with listener(host) as foreign:
        port = foreign.getsockname()[1]
        monkeypatch.setattr(server_runner, "benchmark_ports", lambda *args: [port])
        with pytest.raises(OSError, match=f"127.0.0.1:{port}") as error:
            server_runner.check_ports(SimpleNamespace(), "b")
        assert error.value.errno == errno.EADDRINUSE
        assert "LISTEN" in str(error.value) and str(os.getpid()) in str(error.value)
        assert foreign.fileno() >= 0  # The probe never closes an unrelated listener.


def test_later_busy_port_closes_all_earlier_probe_sockets(monkeypatch):
    with listener() as free:
        available = free.getsockname()[1]
    with listener() as foreign:
        occupied = foreign.getsockname()[1]
        monkeypatch.setattr(server_runner, "benchmark_ports", lambda *args: [available, occupied])
        with pytest.raises(OSError):
            server_runner.check_ports(SimpleNamespace(), "a")
        with socket.socket() as released:
            released.bind(("127.0.0.1", available))
            released.listen(1)


def test_proc_diagnostics_reads_ipv4_ipv6_time_wait_and_listener_owners(tmp_path):
    proc = tmp_path
    (proc / "net").mkdir()
    port = 1940
    (proc / "net/tcp").write_text(
        f"header\n0: 0100007F:{port:04X} 00000000:0000 06 0:0 00:0 0 0 0 0\n"
    )
    (proc / "net/tcp6").write_text(
        f"header\n0: {'0' * 32}:{port:04X} {'0' * 32}:0000 0A 0:0 00:0 0 1000 0 1234\n"
    )
    (proc / "42/fd").mkdir(parents=True)
    (proc / "42/fd/3").symlink_to("socket:[1234]")
    state = server_runner.port_diagnostics(port, proc_root=proc)
    assert state["errors"] == []
    assert [(r["family"], r["state"], r["pids"]) for r in state["sockets"]] == [
        ("tcp", "TIME_WAIT", []),
        ("tcp6", "LISTEN", [42]),
    ]
    assert server_runner.port_diagnostics(port + 1, proc_root=proc)["sockets"] == []


def test_missing_proc_tables_do_not_mask_original_bind_error(tmp_path):
    state = server_runner.port_diagnostics(1940, proc_root=tmp_path)
    assert state["sockets"] == [] and len(state["errors"]) == 2
