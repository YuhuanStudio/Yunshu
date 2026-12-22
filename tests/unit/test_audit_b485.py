"""A layer whose K/V was appended is on record before its attention runs, so an abort trims it."""

from __future__ import annotations

import inspect

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.qwen35 import tree_verify


def test_record_follows_the_append_at_once():
    src = inspect.getsource(tree_verify._tree_forward)
    append = src.index("attn_chain.prepare_qkv(")
    record = src.index('res.records[i] = ("kv",)', append)
    assert record < src.index("tree_attention(", append)
