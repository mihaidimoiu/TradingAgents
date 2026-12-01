"""The suite's network guard: the outside world refused, loopback (an event loop's self-pipe) allowed."""

import socket

import pytest


@pytest.mark.unit
def test_an_outside_address_is_refused():
    with socket.socket() as sock, pytest.raises(OSError, match="tried to reach the network"):
        sock.connect(("203.0.113.1", 443))


@pytest.mark.unit
def test_a_socket_pair_over_loopback_still_connects():
    left, right = socket.socketpair()
    with left, right:
        left.sendall(b"x")
        assert right.recv(1) == b"x"
