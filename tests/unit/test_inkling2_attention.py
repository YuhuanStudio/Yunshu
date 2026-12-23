"""The owned Inkling attention: the banded mask with the sink column built in one kernel equals the stock mask + concatenated sink, and a
forward of the tiny checkpoint is bit-identical with and without the owned modules."""

import os
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

mx = pytest.importorskip("mlx.core")


def _gpu() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


@pytest.mark.parametrize("sliding", [0, 24])
def test_the_sink_column_kernel_equals_the_stock_mask_plus_concatenate(sliding):
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm.models.inkling.language import banded_additive_mask

    from yunshu_engine.arch.inkling2.attn_relbias import banded_sink_mask

    b, lq, h, d_rel, rel_extent = 1, 40, 4, 16, 64
    for s in (40, 150):  # a prompt from scratch and one with a long history
        mx.random.seed(s)
        rel = mx.random.normal((b, lq, h, d_rel)).astype(mx.bfloat16)
        proj = mx.random.normal((d_rel, rel_extent)).astype(mx.bfloat16)
        sinks = mx.random.normal((b, h, lq)).astype(mx.bfloat16)
        keys = mx.zeros((b, 2, s, 8), dtype=mx.bfloat16)
        stock = banded_additive_mask(
            rel, proj, s - lq, s, sliding, rel_extent, shape_ref=keys
        )
        stock = mx.concatenate([stock, sinks[..., None]], axis=-1)
        mine = banded_sink_mask(rel, proj, sinks, keys, sliding, rel_extent)
        assert mine.shape == stock.shape == (b, h, lq, s + 1)
        assert mx.array_equal(mine, stock).item()


def _tiny_dir() -> Path | None:
    root = os.environ.get("M3_MODELS")
    path = (
        Path(root) / "tiny" / "inkling2"
        if root
        else Path(f"{_vpaths.MODELS_SECONDARY}/tiny/inkling2")
    )
    return path if (path / "config.json").exists() else None


def test_the_owned_attention_forward_is_bit_identical_to_the_stock_forward():
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load

    from yunshu_engine import engagement
    from yunshu_engine.arch.inkling2.attention import install

    model, processor = load(str(path))
    lm = model.language_model
    ids = list(range(200, 400))  # past the tiny's 64-token window

    def run():
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        rows = [getattr(out, "logits", out)[:, -1]]
        token = mx.argmax(rows[0], axis=-1)
        for _ in range(6):
            out = lm(token[:, None], cache=cache)
            rows.append(getattr(out, "logits", out)[:, -1])
            token = mx.argmax(rows[-1], axis=-1)
        mx.eval(rows)
        return rows

    stock = run()
    mx.eval(model.parameters())
    memory = mx.get_active_memory()
    swapped = install(model)
    assert swapped > 0
    mx.eval(model.parameters())
    snap = engagement.snapshot
    before = snap().get("inkling2_sink_mask", {}).get("count", 0)
    fused_before = snap().get("inkling2_fused_projections", {}).get("count", 0)
    mine = run()
    after = snap().get("inkling2_sink_mask", {}).get("count", 0)
    assert after > before  # the owned path ran
    fused = [
        m._yunshu_fused for _, m in model.named_modules() if hasattr(m, "_yunshu_fused")
    ]
    if fused:  # bf16 tiny: the fused projections ran on every decode step and cost no second copy of the weights
        assert snap()["inkling2_fused_projections"]["count"] > fused_before
        assert mx.get_active_memory() - memory < 0.5 * sum(
            f.weight.nbytes for f in fused
        )
    diffs = [
        float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max())
        for a, b in zip(stock, mine, strict=True)
    ]
    assert not any(diffs), diffs


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("n_queries", [1, 3])
def test_the_attention_residual_kernel_matches_the_stock_function(n_queries, normalize):
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm.models.inkling2.language import _attention_residual

    from yunshu_engine.arch.inkling2.attn_residual import attn_residual, supported

    mx.random.seed(3)
    width = 2304
    for s in (2, 5, 13):
        states = mx.random.normal((1, s, width)) * 3.0
        query = mx.random.normal((n_queries, width))
        assert supported(states, query)
        got = attn_residual(states, query, normalize)
        want = _attention_residual(
            states[:, None], query if n_queries > 1 else query[0], normalize
        )[:, 0]
        mx.eval(got, want)
        assert got.shape == want.shape
        if float(mx.abs(got - want).max()) < 2e-5 * float(mx.abs(want).max()) + 1e-6:
            continue
        # The stock function's fp32 matmul is not exact on every device / MLX build (a multi-query ``keys @ query.T`` can run on
        # reduced-precision tensor units: ~2^-10 relative error). Then the judge is a float64 reference, not the stock output:
        # the kernel must be at least as close to the truth as the stock function is.
        import numpy as np

        st = np.array(states.astype(mx.float32), dtype=np.float64)
        q = np.array(query, dtype=np.float64).reshape(-1, width)
        keys = st / np.sqrt((st * st).mean(-1, keepdims=True) + 1e-6)
        sc = (keys @ q.T) * width**-0.5
        w = np.exp(sc - sc.max(-2, keepdims=True))
        w = (w / w.sum(-2, keepdims=True)).swapaxes(-1, -2)
        truth = w @ (keys if normalize else st)
        err_got = np.abs(np.array(got, dtype=np.float64) - truth).max()
        err_want = np.abs(np.array(want, dtype=np.float64) - truth).max()
        assert err_got <= max(err_want, 2e-5 * np.abs(truth).max() + 1e-6), (
            err_got,
            err_want,
        )


def test_the_owned_residual_keeps_the_tiny_greedy_tokens():
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load

    from yunshu_engine import engagement
    from yunshu_engine.arch.inkling2 import residual

    model, _ = load(str(path))
    lm = model.language_model
    ids = list(range(200, 400))

    def run():
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        rows = [getattr(out, "logits", out)[:, -1]]
        token = mx.argmax(rows[0], axis=-1)
        toks = [int(token.item())]
        for _ in range(12):
            out = lm(token[:, None], cache=cache)
            rows.append(getattr(out, "logits", out)[:, -1])
            token = mx.argmax(rows[-1], axis=-1)
            toks.append(int(token.item()))
        return rows, toks

    stock_rows, stock = run()
    assert residual.install(model) > 0
    before = engagement.snapshot().get("inkling2_attn_residual", {}).get("count", 0)
    rows, mine = run()
    assert engagement.snapshot()["inkling2_attn_residual"]["count"] > before
    assert mine == stock
    worst = max(
        float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max())
        for a, b in zip(stock_rows, rows, strict=True)
    )
    scale = max(float(mx.abs(a.astype(mx.float32)).max()) for a in stock_rows)
    assert worst < 0.02 * scale, (worst, scale)


def test_the_four_kernel_moe_matches_the_stock_block_and_its_expert_choice():
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as lang

    from yunshu_engine import engagement
    from yunshu_engine.arch.inkling2 import moe as moe_mod

    model, _ = load(str(path))
    blocks = [m for _, m in model.named_modules() if isinstance(m, lang.SparseMoE)]
    mx.random.seed(11)
    xs = [(mx.random.normal((1, 1, 2304)) * 1.5).astype(mx.bfloat16) for _ in range(12)]
    want = [[b(x) for x in xs] for b in blocks]
    mx.eval(want)
    assert moe_mod.install(model) == len(blocks)
    before = engagement.snapshot().get("inkling2_moe_decode", {}).get("count", 0)
    got = [[b(x) for x in xs] for b in blocks]
    mx.eval(got)
    assert engagement.snapshot()["inkling2_moe_decode"]["count"] - before == len(
        blocks
    ) * len(xs)
    for ws, gs in zip(want, got, strict=True):
        for w, g in zip(ws, gs, strict=True):
            assert mx.array_equal(w, g).item()  # bit-equal to the stock block


def test_the_owned_moe_keeps_the_tiny_greedy_tokens():
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load

    from yunshu_engine.arch.inkling2 import moe as moe_mod

    model, _ = load(str(path))
    lm = model.language_model
    ids = list(range(200, 400))

    def run():
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
        toks = [int(token.item())]
        for _ in range(12):
            out = lm(token[:, None], cache=cache)
            token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
            toks.append(int(token.item()))
        return toks

    stock = run()
    moe_mod.install(model)
    assert run() == stock


def test_the_decode_side_copies_are_lossy_but_close_and_dropping_them_restores_the_dense_decode():
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load

    from yunshu_engine.arch.inkling2 import attention

    model, _ = load(str(path))
    lm = model.language_model
    ids = list(range(200, 400))
    attention.install(model)
    forced = [5, 17, 3, 90, 41, 7, 250, 66]

    def run():
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        rows = [getattr(out, "logits", out)[:, -1].astype(mx.float32)]
        for t in forced:
            out = lm(mx.array([[t]]), cache=cache)
            rows.append(getattr(out, "logits", out)[:, -1].astype(mx.float32))
        mx.eval(rows)
        return rows

    dense = run()
    assert attention.set_decode_quant(model, 8) > 0
    quant = run()
    assert mx.array_equal(dense[0], quant[0]).item()  # prefill reads the dense weights
    scale = max(float(mx.abs(r).max()) for r in dense)
    worst = max(
        float(mx.abs(a - b).max()) for a, b in zip(dense[1:], quant[1:], strict=True)
    )
    assert 0 < worst < 0.15 * scale, (
        worst,
        scale,
    )  # decode reads the 8-bit copies: different, but close
    attention.set_decode_quant(model, None)
    again = run()
    assert all(mx.array_equal(a, b).item() for a, b in zip(dense, again, strict=True))
