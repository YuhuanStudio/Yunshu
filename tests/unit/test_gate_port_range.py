from __future__ import annotations

import inspect
import random
import socket

import pytest

from yunshu_verify import gate

BAND = 9  # the product band's width: 18990-18998 inclusive


def _reserve_band(n: int = BAND, tries: int = 200):
    """n contiguous loopback ports this test holds for its lifetime — a band of its own.

    The shared bench band (18990-18999) belongs to every worker's scans, other agents'
    servers and the console's browser suite: holding it was a skip whenever an external
    process got there first (the 12-16 tip gate, run 1 of 5 — "cannot bind port 18990"),
    and a skip that happens only when something else holds a port is a flake in skip form.
    A random base in the registered range — away from the bench band and from the kernel's
    ephemeral assignments (49152+) — makes a nine-port collision vanishingly rare; the
    retries make it unreachable, and the last resort fails loudly rather than skipping."""
    for _ in range(tries):
        base = random.randrange(20000, 45000 - n)
        socks = []
        ok = True
        for p in range(base, base + n):
            s = socket.socket()
            try:
                s.bind(("127.0.0.1", p))
                s.listen(1)
            except OSError:
                s.close()
                ok = False
                break
            socks.append(s)
        if ok:
            return base, socks
        for s in socks:
            s.close()
    pytest.fail(f"could not reserve a contiguous {n}-port band after {tries} tries")


def _release(socks):
    for s in socks:
        s.close()


def test_gate_job_port_never_returns_18999():
    # The product band is 18990-18998: 18999 stays outside the scan by the defaults
    # themselves (pinned here, so the policy is covered without holding the shared band).
    params = inspect.signature(gate._free_port).parameters
    assert (params["first"].default, params["last"].default) == (18990, 18998)
    # And the scan stops at `last`: on a band the test reserves itself, an all-busy band
    # raises instead of returning the port past it.
    base, held = _reserve_band()
    try:
        with pytest.raises(RuntimeError):
            gate._free_port(base, base + BAND - 1)
    finally:
        _release(held)


def test_gate_job_port_raises_when_the_range_is_all_busy():
    base, held = _reserve_band()
    try:
        with pytest.raises(RuntimeError, match=str(base)):
            gate._free_port(base, base + BAND - 1)
    finally:
        _release(held)


def test_gate_job_port_picks_a_free_port_in_range():
    base, held = _reserve_band()
    try:
        # Free the band's second port: the scan skips the held first one and takes it —
        # the exact port, not just "somewhere in range".
        held[1].close()
        assert gate._free_port(base, base + BAND - 1) == base + 1
    finally:
        _release(held)
