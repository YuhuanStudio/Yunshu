from __future__ import annotations

import socket

import pytest

from yunshu_verify import gate


def _hold(ports):
    socks = []
    for p in ports:
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
            s.listen(1)
        except OSError:
            s.close()
            for x in socks:
                x.close()
            pytest.skip(f"cannot bind port {p} for the test")
        socks.append(s)
    return socks


def _release(socks):
    for s in socks:
        s.close()


def test_gate_job_port_never_returns_18999():
    held = _hold(range(18990, 18999))
    try:
        with pytest.raises(RuntimeError):
            gate._free_port()
    finally:
        _release(held)


def test_gate_job_port_raises_when_the_range_is_all_busy():
    held = _hold(range(18990, 18999))
    try:
        with pytest.raises(RuntimeError, match="18990"):
            gate._free_port()
    finally:
        _release(held)


def test_gate_job_port_picks_a_free_port_in_range():
    held = _hold([18990])
    try:
        assert 18991 <= gate._free_port() <= 18998
    finally:
        _release(held)
