"""Sizing the MTP head's K/V reads buffer shapes, never ``keys`` (which merges a segmented cache)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.round_driver.driver import _head_kv_token_bytes  # noqa: E402


class Segmented:
    @property
    def keys(self):
        raise AssertionError("merged")

    def kv_buffers(self):
        k = mx.zeros((1, 2, 3, 4), dtype=mx.bfloat16)
        return [k, k]


def test_shape_comes_from_the_buffers():
    row = SimpleNamespace(mtp_cache=[Segmented()])
    assert _head_kv_token_bytes(row) == 2 * 2 * 4 * 2
