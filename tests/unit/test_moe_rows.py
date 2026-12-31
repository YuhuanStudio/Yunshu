"""Rows that reach a sparse-MoE block in lockstep run its upstream call once stacked; every row's result equals its one-row call."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("greenlet")

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.kernels import moe_rows, row_lockstep, window_rows  # noqa: E402

# the routed expert gather takes bf16 weights on Metal only
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

D, FF, E = 256, 128, 16


class _Block(nn.Module):
    """The Qwen3-style sparse block (linear router, softmax top-k, SwitchGLU)."""

    def __init__(self, top_k: int) -> None:
        super().__init__()
        from mlx_lm.models.switch_layers import SwitchGLU

        self.top_k = top_k
        self.gate = nn.Linear(D, E, bias=False)
        self.switch_mlp = SwitchGLU(D, FF, E)

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)


class _F32Gate(nn.Module):
    """A router with its own float32 matmul (the GLM-5 / DeepSeek-V4 shape): not a plain linear."""

    def __init__(self, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.weight = mx.random.normal((E, D)).astype(mx.float32)

    def __call__(self, x):
        logits = x.astype(mx.float32) @ self.weight.T
        inds = mx.argpartition(-logits, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        return inds, mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1)


class _Block2(nn.Module):
    def __init__(self, top_k: int) -> None:
        super().__init__()
        from mlx_lm.models.switch_layers import SwitchGLU

        self.top_k = top_k
        self.gate = _F32Gate(top_k)
        self.switch_mlp = SwitchGLU(D, FF, E)
        self.shared = nn.Linear(D, D, bias=False)

    def __call__(self, x):
        inds, w = self.gate(x)
        y = self.switch_mlp(x, inds)
        return (y * w[..., None].astype(y.dtype)).sum(axis=-2) + self.shared(x)


class _Wrap(nn.Module):
    def __init__(self, block) -> None:
        super().__init__()
        self.block = block


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    from yunshu_engine.blocks import linear as shared_linear
    from yunshu_engine.kernels.omlx import row_exact_qmv

    monkeypatch.setattr(
        shared_linear, "_QUANTIZED_LINEAR", row_exact_qmv.quantized_linear
    )
    monkeypatch.setattr(
        shared_linear, "_QUANTIZED_SUPPORTED", row_exact_qmv.row_supported
    )
    window_rows.install()
    engagement.reset()
    for k in row_lockstep.STATS:
        row_lockstep.STATS[k] = 0
    for k in moe_rows.STATS:
        moe_rows.STATS[k] = 0
    yield
    moe_rows.uninstall()
    window_rows.uninstall()


def _build(cls, top_k):
    mx.random.seed(3)
    wrap = _Wrap(cls(top_k))
    wrap.apply(
        lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 and a.ndim else a
    )
    if cls is _Block2:
        wrap.block.gate.weight = mx.random.normal((E, D)).astype(mx.float32)
    nn.quantize(
        wrap,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: (
            hasattr(m, "to_quantized") and "gate" not in p and "shared" not in p
        ),
    )
    mx.eval(wrap.parameters())
    window_rows.mark(wrap)
    return wrap


@pytest.mark.parametrize("cls,top_k", [(_Block, 4), (_Block, 8), (_Block2, 4)])
@pytest.mark.parametrize("rows", [2, 3, 8])
def test_stacked_rows_equal_the_one_row_calls(cls, top_k, rows):
    wrap = _build(cls, top_k)
    xs = [mx.random.normal((1, 1, D)).astype(mx.bfloat16) for _ in range(rows)]
    ref = [wrap.block(x) for x in xs]
    mx.eval(ref)
    assert moe_rows.install(wrap) == 1
    out = row_lockstep.run_rows([lambda x=x: wrap.block(x) for x in xs])
    for a, b in zip(out, ref, strict=True):
        assert a.shape == b.shape and bool(mx.array_equal(a, b))
    assert moe_rows.STATS["rows"] == rows or rows > moe_rows.row_cap(wrap.block)
    assert engagement.snapshot()["moe_rows"]["count"] >= 1


def test_a_call_over_the_row_cap_is_cut_into_groups_and_still_exact():
    wrap = _build(_Block, 8)  # cap 7: eight rows run 7 stacked + 1 stock
    xs = [mx.random.normal((1, 1, D)).astype(mx.bfloat16) for _ in range(8)]
    ref = [wrap.block(x) for x in xs]
    moe_rows.install(wrap)
    out = row_lockstep.run_rows([lambda x=x: wrap.block(x) for x in xs])
    assert all(bool(mx.array_equal(a, b)) for a, b in zip(out, ref, strict=True))
    assert (
        moe_rows.STATS["calls"] == 1
        and moe_rows.STATS["rows"] == 7
        and moe_rows.STATS["stock"] == 1
    )


def test_a_row_alone_and_a_multi_position_call_run_stock():
    wrap = _build(_Block, 4)
    moe_rows.install(wrap)
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    ref = wrap.block(x)
    (out,) = row_lockstep.run_rows([lambda: wrap.block(x)]) or [None]
    assert bool(mx.array_equal(out, ref)) and moe_rows.STATS["calls"] == 0
    window = mx.random.normal((1, 3, D)).astype(mx.bfloat16)
    out = row_lockstep.run_rows(
        [lambda: wrap.block(window), lambda: wrap.block(window)]
    )
    assert moe_rows.STATS["calls"] == 0
    assert engagement.snapshot()["moe_rows_declined_not_one_position"]["count"] == 2
    assert all(bool(mx.array_equal(o, wrap.block(window))) for o in out)


def test_install_is_idempotent_and_uninstall_restores_the_classes():
    wrap = _build(_Block, 4)
    cls = type(wrap.block)
    assert moe_rows.install(wrap) == 1 and moe_rows.install(wrap) == 1
    assert type(wrap.block) is not cls and issubclass(type(wrap.block), cls)
    moe_rows.uninstall()
    assert type(wrap.block) is cls
