# ruff: noqa: F821
"""Flash-Next attention epilogue (transpose + sigmoid gate in one launch) equals upstream's final line bit for bit on both
attention paths of the Qwen4 forward (dense ``_attention``, sparse ``_qsa_attention``), and replaces 3 dispatches with 1
(the dispatch count needs the metalrt interposer: skipped without it)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
ql = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")

from mlx_vlm.speculative.cache_state import start_speculative_cache  # noqa: E402

from yunshu_engine import engagement
from yunshu_engine.arch.qwen4.kernels import qwen4_attn_epilogue as epi  # noqa: E402


@pytest.fixture(scope="module")
def lm():
    from scripts.research.phaseb_verify import native_tiny

    return native_tiny()


def _attention_index(lm):
    return next(i for i, layer in enumerate(lm.model.layers) if not layer.is_linear)


def _attend(lm, context, width, upstream, monkeypatch):
    """The attention layer's output for a ``width``-token window after ``context`` tokens, upstream or patched."""
    cls = type(ql._QWEN4_BATCH_INVARIANT_FORWARD)
    epi.install()
    if upstream:
        monkeypatch.setattr(cls, "_attention", epi.ORIGINAL["dense"])
        monkeypatch.setattr(cls, "_qsa_attention", epi.ORIGINAL["sparse"])
    model = lm.model
    cache = lm.make_cache()
    lm(mx.array([[1 + (5 * i) % 60 for i in range(context)]]), cache=cache)
    mx.eval([c.state for c in cache if hasattr(c, "state")])
    index = _attention_index(lm)
    attn = model.layers[index].self_attn
    dims = model.args.hidden_size
    mixed = (mx.random.normal((1, width, dims), key=mx.random.key(3)) * 0.5).astype(
        mx.bfloat16
    )
    txn = start_speculative_cache(cache, width)
    try:
        off = int(cache[model.fa_idx].offset)
        position = (off + mx.arange(width, dtype=mx.int64))[None]
        mask = ql._create_qwen3_5_attention_mask(mixed, cache[model.fa_idx])
        out = ql._QWEN4_BATCH_INVARIANT_FORWARD._qsa_attention(
            attn, mixed, cache[index], position, mask
        )
        mx.eval(out)
        return out
    finally:
        txn.abort()


def _engaged() -> dict[str, int]:
    return {b: engagement.value(f"qsa.epilogue.{b}") for b in ("dense", "sparse")}


@pytest.mark.parametrize(
    "context,width",
    [(5, 1), (5, 2), (5, 5), (20, 1), (20, 2), (90, 1), (90, 2), (90, 4)],
)
def test_both_paths_equal_upstream(lm, context, width, monkeypatch):
    want = _attend(lm, context, width, True, monkeypatch)
    before = _engaged()
    got = _attend(lm, context, width, False, monkeypatch)
    # bit-identical, NaN included: in the paravirtual ci-local pass this tiny random model's upstream output is NaN at context 90 (both paths),
    # and a NaN that upstream produces and the epilogue reproduces is equal
    assert mx.array_equal(want, got, equal_nan=True).item()
    assert sum(_engaged().values()) > sum(before.values()), (
        "the epilogue did not engage"
    )


def test_sparse_and_dense_both_engage(lm, monkeypatch):
    engagement.reset()
    _attend(
        lm, 5, 2, False, monkeypatch
    )  # the tiny model's top-k is 2 blocks of 4: short contexts stay dense
    _attend(lm, 90, 2, False, monkeypatch)
    assert min(_engaged().values()) > 0


def test_install_raises_when_upstream_changed():
    def fake(self, attention, x):
        return x

    with pytest.raises(RuntimeError, match="no longer ends"):
        epi.rebuilt(fake, "q", "dense")


def test_dispatches_drop():
    """Needs DYLD_INSERT_LIBRARIES=.../libmetalrt_trace2.dylib (gpuq job); skipped otherwise."""
    from yunshu_engine import gpu_window

    if gpu_window._lib() is None:
        pytest.skip("metalrt interposer not loaded")
    heads, dim, length = 24, 256, 2
    out = mx.random.normal((1, heads, length, dim)).astype(mx.bfloat16)
    qp = mx.random.normal((1, length, heads * 2 * dim)).astype(mx.bfloat16)
    mx.eval(out, qp)

    class At:
        num_attention_heads = heads

    def upstream():
        _, gate = mx.split(qp.reshape(1, length, heads, -1), 2, axis=-1)
        return out.transpose(0, 2, 1, 3).reshape(1, length, -1) * mx.sigmoid(
            gate.reshape(1, length, -1)
        )

    def count(fn):
        mx.eval(fn())
        mx.synchronize()
        gpu_window.stage_begin()
        mx.eval(fn())
        mx.synchronize()
        return gpu_window.stage_end()

    base = count(upstream)
    fused = count(lambda: epi.gated(out, qp, At, "dense"))
    print(f"epilogue dispatches: upstream {base}, fused {fused}")
    assert mx.array_equal(upstream(), epi.gated(out, qp, At, "dense")).item()
    assert fused <= base - 2, (base, fused)


def test_long_windows_keep_the_upstream_ops():
    """Replayed prefill tails (more than MAX_ROWS rows) are not fused: same bits, no epilogue launch."""
    heads, dim, length = 4, 64, 12

    class At:
        num_attention_heads = heads

    out = mx.random.normal((1, heads, length, dim)).astype(mx.bfloat16)
    qp = mx.random.normal((1, length, heads * 2 * dim)).astype(mx.bfloat16)
    _, gate = mx.split(qp.reshape(1, length, heads, -1), 2, axis=-1)
    want = out.transpose(0, 2, 1, 3).reshape(1, length, -1) * mx.sigmoid(
        gate.reshape(1, length, -1)
    )
    before = _engaged()
    got = epi.gated(out, qp, At, "dense")
    assert mx.array_equal(want, got).item()
    assert before == _engaged()
    fused = epi.gated(
        out[:, :, :8], qp[:, :8], At, "dense"
    )  # 8 rows: fused, still equal
    assert mx.array_equal(want[:, :8], fused).item()
    assert _engaged()["dense"] == before["dense"] + 1


def test_install_sees_through_the_ragged_kv_wrapper():
    """``blocks/kv.install`` wraps the base ``_attention`` (a full test run installs it first): the epilogue still finds upstream's."""
    from mlx_vlm.models.qwen3_5 import speculative_verifier as sv

    original = epi._upstream(
        sv.Qwen3_5BatchInvariantForward.__dict__["_attention"],
        sv.Qwen3_5BatchInvariantForward,
        "_attention",
    )
    assert original.__module__ == sv.__name__

    # a closure over the upstream function, as kv.install's wrapper has
    def make(vorig):
        def _v_attention(self, *a, **k):
            return vorig(self, *a, **k)

        return _v_attention

    wrapped = make(original)
    assert (
        epi._upstream(wrapped, sv.Qwen3_5BatchInvariantForward, "_attention")
        is original
    )


def _dense_like(with_pair):
    """A function whose source has the gate line and, when asked, upstream's two-position single-call branch."""
    if with_pair:

        def dense(self, attention, x):
            output = None
            length = 2
            if output is None and length == 2:
                output = "pair"
            output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
            return self._linear(attention.o_proj, output * mx.sigmoid(gate))

        return dense

    def dense(self, attention, x):
        output = None
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self._linear(attention.o_proj, output * mx.sigmoid(gate))

    return dense


def test_a_two_position_window_no_longer_takes_the_single_masked_call():
    """Upstream attends a pair in one call over prefix + 2 keys with a mask; the plain step attends over prefix + 1 keys without one, and
    the two are not bit-equal (sdpa_pair_bits.py), which flipped a near-tie after a spec-on pair at key 1023. The dense method is rebuilt
    without that branch (a pair takes the per-position one), and a changed upstream raises."""
    new = epi.rebuilt(_dense_like(True), "q", "dense")
    assert new._yunshu_epilogue
    with pytest.raises(RuntimeError, match="two-position"):
        epi.rebuilt(_dense_like(False), "q", "dense")
    # the sparse method has no such branch to replace, but must project the indexer once (the dense-window shortcut follows that line)
    with pytest.raises(RuntimeError, match="project"):
        epi.rebuilt(_dense_like(False), "q", "sparse")


def test_the_rebuilt_method_follows_its_module():
    """A dispatcher put into the module after the rebuild is the one called: with a copy of the module's names the method
    kept upstream's, which cannot read the two-segment K / V our dispatcher makes the cache hand out."""
    import types

    module = types.ModuleType("fake_language")
    source = _dense_like(True)
    module.dispatch = lambda: "upstream"
    dense = types.FunctionType(source.__code__, module.__dict__, source.__name__)
    new = epi.rebuilt(dense, "q", "dense")
    assert new.__globals__ is module.__dict__
    module.dispatch = lambda: "ours"
    assert new.__globals__["dispatch"]() == "ours"


def test_dense_window_records_keys_only_while_the_prefix_fits_the_budget():
    from types import SimpleNamespace

    idx = SimpleNamespace(
        compress_ratio=4,
        block_topk=2,
        n_heads=2,
        kv_heads=1,
        head_dim=3,
        _default_position_ids=lambda b, past, n: ("pos", past, n),
    )
    attention = SimpleNamespace(indexer=idx)
    seen = []
    cache = SimpleNamespace(
        index_offset=4, offset=4, update_indexer=lambda k, p: seen.append((k.shape, p))
    )
    projected = mx.zeros((1, 3, 9))
    assert epi.dense_window(attention, cache, projected, None, True)
    assert seen == [((1, 3, 3), ("pos", 4, 3))]
    assert not epi.dense_window(attention, cache, projected, None, False)
    cache.index_offset = 6  # 9 // 4 = 2 blocks still fit, 4 more tokens do not
    assert epi.dense_window(attention, cache, projected, None, True)
    cache.index_offset = 12
    assert not epi.dense_window(attention, cache, projected, None, True)
    assert len(seen) == 2
