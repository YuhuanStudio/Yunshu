"""The device-side PLE lookup is bit-equal to upstream's host-synced ShardedEmbedding, and needs no host evaluation."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from yunshu_engine.arch.qwen4 import ple_device
from yunshu_engine.arch.qwen4.family import qwen4_first_module

language = qwen4_first_module("language")
pytestmark = pytest.mark.skipif(
    language is None, reason="mlx_vlm without a Qwen4 module"
)


def _table(rows=700, dims=64, shards=7, bits=4, group=32, seed=3):
    mx.random.seed(seed)
    table = language.ShardedEmbedding(rows, dims, shards)
    for shard in table.shards:
        shard.weight = mx.random.normal(shard.weight.shape) * 0.05
    nn.quantize(
        table,
        group_size=group,
        bits=bits,
        class_predicate=lambda p, m: isinstance(m, nn.Embedding),
    )
    mx.eval(table.parameters())
    return table


def _bits(x):
    return np.asarray(x.view(mx.uint16)).tobytes()


@pytest.fixture(autouse=True)
def _restore():
    yield
    ple_device.uninstall()


@pytest.mark.parametrize("groups", [1, 3, 4, 7])
@pytest.mark.parametrize("bits,group", [(4, 32), (4, 64), (8, 64)])
def test_stacked_lookup_equals_upstream_bit_for_bit(bits, group, groups):
    table = _table(bits=bits, group=group)
    rng = np.random.default_rng(1)
    ids = mx.array(rng.integers(0, 700, size=(3, 11)), dtype=mx.int64)
    want = table(ids)
    assert ple_device.stack(table, groups)
    assert table.shards == []
    ple_device.install()
    got = table(ids)
    mx.eval(want, got)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert _bits(got) == _bits(want)


def test_a_negative_zero_row_keeps_upstream_sign():
    table = _table(rows=64, dims=32, shards=2)
    for (
        shard
    ) in table.shards:  # scale 0, bias -0.0 -> every dequantized value is -0.0 or 0.0
        shard.scales = mx.zeros_like(shard.scales)
        shard.biases = mx.full(shard.biases.shape, -0.0, dtype=shard.biases.dtype)
    ids = mx.array([[0, 5, 40, 63]], dtype=mx.int64)
    want = table(ids)
    assert ple_device.stack(table)
    ple_device.install()
    got = table(ids)
    mx.eval(want, got)
    assert _bits(got) == _bits(want)


def test_lookup_builds_without_evaluating_its_ids(monkeypatch):
    table = _table()
    assert ple_device.stack(table)
    ple_device.install()
    lazy = mx.array([[3, 9]], dtype=mx.int64) + mx.array([[1, 1]], dtype=mx.int64)

    def boom(*_a, **_k):
        raise AssertionError("the lookup evaluated an array while building")

    monkeypatch.setattr(mx, "eval", boom)  # upstream's lookup calls mx.eval(flat) here
    out = table(lazy)
    monkeypatch.undo()
    assert out.shape == (1, 2, 64)
    mx.eval(out)


def test_unquantized_shards_keep_upstream_and_are_counted():
    from yunshu_engine import fallbacks

    mx.random.seed(0)
    table = language.ShardedEmbedding(100, 32, 4)
    fallbacks.reset()
    assert not ple_device.stack(table)
    assert len(table.shards) == 4
    assert fallbacks.counts()["ple_device"]["count"] == 1
