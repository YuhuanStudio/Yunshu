"""An array kept in a process-wide cache must be evaluated: a lazy one belongs to the stream of the thread that built it."""

from __future__ import annotations

import threading

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.kernels import ragged_attention as ra


def test_the_cached_arange_can_be_read_on_another_thread(monkeypatch):
    monkeypatch.setattr(ra, "_ARANGE", {})
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # built here (a test, or a thread that is later replaced) and not used
        ra._arange(7)
        got: list = []

        def read():
            try:
                got.append((ra._arange(7) + 1).tolist())
            except RuntimeError as error:
                got.append(str(error))

        other = threading.Thread(target=read)
        other.start()
        other.join()
    finally:
        mx.set_default_device(previous)
    assert got == [[1, 2, 3, 4, 5, 6, 7]]
