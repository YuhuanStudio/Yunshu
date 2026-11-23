"""split_ops: short spans reach the stock kernel's tiled regime by repeating tokens, and tile-pad the gate / hyper mix."""

import mlx.core as mx
import pytest

from yunshu_engine.kernels import gdn_prefill, split_ops

EXPERTS, TOPK = 8, 2  # tokens needed: ceil(4 * 8 / 2) = 16


@pytest.fixture(autouse=True)
def _generic_split_engaged(monkeypatch):
    """The generic layer enters the prefill scope only after its split install enabled split mode."""
    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: True)


def test_tokens_needed_reaches_four_pairs_per_expert():
    assert split_ops.tokens_needed(288, 8) == 144
    assert split_ops.tokens_needed(256, 6) == 171
    assert 171 * 6 >= 4 * 256 > 170 * 6


class _FakeSwitch:
    """A SwitchGLU stand-in whose result depends on the call's row count below the tiled threshold (the vector kernel)."""

    class _Bank:
        weight = mx.zeros((EXPERTS, 4, 4))

    gate_proj = _Bank()
    calls: list = []

    def __call__(self, x, indices, weights=None, shared=None, residual=None):
        rows = int(x.shape[1])
        self.calls.append(rows)
        y = x * 2.0
        if rows * int(indices.shape[-1]) < 4 * EXPERTS:
            y = y + 2**-6  # a different arithmetic below 4 routed pairs per expert
        return y


@pytest.fixture
def switch():
    cls = split_ops._switch_class(_FakeSwitch)
    obj = cls()
    obj._split_experts = EXPERTS
    obj.calls = []
    for key in split_ops.CALLS:
        split_ops.CALLS[key] = 0
    monkey_min = split_ops.MIN_ROWS
    split_ops.MIN_ROWS = 4
    yield obj
    split_ops.MIN_ROWS = monkey_min


def test_a_short_span_is_padded_to_the_tiled_regime_and_equals_the_long_call(switch):
    x = mx.random.normal((1, 40, 4))
    idx = mx.zeros((1, 40, TOPK), dtype=mx.int32)
    with gdn_prefill.prefill_scope():
        whole = switch(x, idx)
        part = switch(x[:, :5], idx[:, :5])
    assert bool(mx.array_equal(whole[:, :5], part))
    assert switch.calls == [40, 16]  # the 5-row span ran as 16 tokens (4 * 8 / 2)
    assert (
        split_ops.CALLS["switch_padded"] == 1 and split_ops.CALLS["switch_direct"] == 1
    )


def test_outside_a_prefill_scope_and_below_the_minimum_the_call_is_untouched(switch):
    x = mx.random.normal((1, 5, 4))
    idx = mx.zeros((1, 5, TOPK), dtype=mx.int32)
    switch(x, idx)
    with gdn_prefill.prefill_scope():
        switch(x[:, :2], idx[:, :2])
    assert switch.calls == [5, 2] and sum(split_ops.CALLS.values()) == 0


def test_tiled_linear_pads_a_short_span_to_one_tile(monkeypatch):
    seen = []

    def original(module, x):
        seen.append(int(x.shape[1]))
        return x[..., :2] * 1.0

    wrapped = split_ops._padded_tiled_linear(original)
    x = mx.random.normal((1, 100, 6))
    with gdn_prefill.prefill_scope():
        y = wrapped(None, x)
        wrapped(None, mx.random.normal((1, 300, 6)))
    wrapped(None, x)
    assert seen == [split_ops.TILE, 300, 100] and y.shape == (1, 100, 2)
