"""Real TCP regression for consecutive fresh-server experiment phases."""

import errno
import socket

import pytest

from tools.pd.bench_recompute.run_length_coverage import check_ports


def listener(host="127.0.0.1", port=0):
    result = socket.socket()
    try:
        result.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        result.bind((host, port))
        result.listen(1)
        return result
    except BaseException:
        result.close()
        raise


def test_phase_switch_allows_time_wait_and_releases_probe_socket():
    with listener() as previous:
        port = previous.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            peer, _ = previous.accept()
            with peer:
                peer.settimeout(2)
                peer.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b""
                client.shutdown(socket.SHUT_WR)
                assert peer.recv(1) == b""
    with socket.socket() as bare:
        with pytest.raises(OSError) as error:
            bare.bind(("127.0.0.1", port))
        assert error.value.errno == errno.EADDRINUSE
    check_ports([port])
    check_ports([port])
    with listener(port=port):
        pass


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_live_listener_is_rejected_without_closing_foreign_socket(host):
    with listener(host) as foreign:
        port = foreign.getsockname()[1]
        with pytest.raises(OSError, match=f"127.0.0.1:{port}") as error:
            check_ports([port])
        assert error.value.errno == errno.EADDRINUSE
        assert foreign.fileno() >= 0


def test_later_busy_port_releases_earlier_probe_sockets():
    with listener() as free:
        available = free.getsockname()[1]
    with listener() as foreign:
        with pytest.raises(OSError):
            check_ports([available, foreign.getsockname()[1]])
        with listener(port=available):
            pass
