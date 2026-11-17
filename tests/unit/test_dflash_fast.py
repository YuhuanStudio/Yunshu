"""Fast tree admission and transaction helpers preserve fallback semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from yunshu_engine.arch.qwen35 import dflash_fast as fast  # noqa: E402
from yunshu_engine.arch.qwen35 import tree_verify as tv


def test_chain_handoff_preserves_cache_copy_history_and_bonus():
    from yunshu_engine.arch.qwen35.dflash_copy import resume_chain
    from yunshu_engine.copy_drafter import CopyDrafter

    draft = SimpleNamespace(accept_lens=[3, 4], config=SimpleNamespace())
    copy = CopyDrafter(max_draft=15)
    copy.extend([1, 2, 3, 4])
    draft_cache = [object()]
    target_cache = [object()]
    hidden = object()
    seen = []

    def original(model, proxy, cache, taps, **kw):
        assert proxy.reset(model) is draft_cache
        assert proxy._copy is copy
        assert cache is target_cache and taps is hidden
        assert proxy._seen_rounds == 2
        assert kw == dict(first_bonus=4, max_tokens=17, sampler=None)
        try:
            yield 5, None
            yield 6, None
        finally:
            seen.append("closed")

    iterator = resume_chain(
        original,
        None,
        draft,
        target_cache,
        hidden,
        copy=copy,
        draft_cache=draft_cache,
        first_bonus=4,
        max_tokens=17,
        sampler=None,
    )
    assert next(iterator) == (5, None)
    iterator.close()
    assert seen == ["closed"]


def test_verifier_delegates_feed_forward_without_global_mutation(monkeypatch):
    from yunshu_engine.kernels import lane_virtual

    class Base:
        def _linears(self, members, x):
            return ("original", x)

        def _feed_forward(self, members, x):
            return self._linears(members, x)

    original = Base()
    method = original._linears.__func__
    proxy = fast.Verifier(original)
    monkeypatch.setattr(lane_virtual, "grouped_linears", lambda *_: ("virtual", 17))
    assert proxy._feed_forward((1, 2), 3) == ("virtual", 17)
    assert original._linears.__func__ is method
    monkeypatch.setattr(lane_virtual, "grouped_linears", lambda *_: None)
    assert proxy._feed_forward((1, 2), 3) == ("original", 3)


def test_cached_gate_record_commits_once_with_the_same_conv_path(monkeypatch):
    class Rows(tuple):
        def replay(self, layer, state, path, count):
            calls.append((layer, state, path.copy(), count.copy()))
            return np.full_like(state, 7)

    class Cache(list):
        pass

    monkeypatch.setattr(
        tv,
        "mx",
        SimpleNamespace(
            array=lambda v, **_: np.array(v),
            int32=np.int32,
            concatenate=np.concatenate,
            take=np.take,
        ),
    )
    calls = []
    state = np.ones((1, 1))
    conv = np.zeros((1, 3, 1))
    mixed = np.arange(3).reshape(1, 3, 1)
    rows = Rows((1, 2, 3, 4))
    layer = object()
    cache = [Cache([conv, state])]
    result = SimpleNamespace(
        shape=SimpleNamespace(width=3),
        n0=42,
        records={0: ("gdn", layer, state, conv, mixed, rows)},
    )
    tv.tree_commit(None, cache, result, [0, 2])
    assert len(calls) == 1 and calls[0][0] is layer and calls[0][1] is state
    assert calls[0][2].tolist() == [0, 2, 0] and calls[0][3].tolist() == [2]
    assert cache[0][1].tolist() == [[7.0]]
    assert cache[0][0].reshape(-1).tolist() == [0, 0, 2]
    assert cache[0]._omlx_gdn_pending is None


def test_private_projection_bundle_does_not_keep_the_model_alive(monkeypatch):
    import gc
    import weakref

    import mlx.nn as nn

    from yunshu_engine.blocks import linear as lane_linear

    class Quantized:
        pass

    class Converted:
        weight = object()
        sbt = object()

    class Parent:
        def __init__(self):
            self.child = Quantized()

        def named_modules(self):
            return [("", self)]

        def children(self):
            return {"child": self.child}

        def update_modules(self, values):
            self.__dict__.update(values)

    monkeypatch.setattr(nn, "QuantizedLinear", Quantized)
    monkeypatch.setattr(lane_linear, "eligible", lambda *_: True)
    monkeypatch.setattr(
        lane_linear.LaneLinear, "from_quantized", lambda *_: Converted()
    )
    monkeypatch.setattr(fast.mx, "eval", lambda *_: None)
    model = Parent()
    ref = weakref.ref(model)
    original = model.child
    bundle = fast.PrivateProjections(model)
    bundle.bind(True)
    assert isinstance(model.child, Converted)
    bundle.bind(False)
    assert model.child is original
    del model
    gc.collect()
    assert ref() is None
    bundle.bind(False)  # no parent retention or stale-model lookup


def test_supported_rejects_a_missing_decoder(monkeypatch):
    from yunshu_engine.kernels.tensorfold import lane_qmm

    monkeypatch.setattr(lane_qmm, "_resolve_variant", lambda: "m5")
    monkeypatch.setattr(tv, "supported", lambda *_: True)
    monkeypatch.setattr(tv, "lane_projections", lambda *_: True)
    draft = SimpleNamespace(
        candidate_selector=object(),
        config=SimpleNamespace(
            block_size=8, layer_types=["sliding_attention"], sliding_window=16
        ),
    )
    assert not fast.supported(None, draft)


def test_gathered_prework_reads_the_window_in_kernel():
    source = fast.prework_source()
    assert "conv_idx[" in source and "conv_prev[" in source
    assert "conv_state" not in source and "conv_out" not in source
    # the conv taps, sums and activation lines are the omlx kernel's own
    from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_gdn_prework as gp

    for line in (
        "acc += float(xv) * float(conv_w[channel * 4 + tap]);",
        "const T act = conv * ((conv < T(0)) ? sy : T(1) - sy);",
    ):
        assert line in gp._SOURCE and line in source


def test_gathered_prework_carries_the_rendered_qk_epsilon():
    # the raw omlx source holds a marker Metal cannot compile; the 27B server's tree verify failed on it
    from yunshu_engine.kernels import gdn_qk_eps

    source = fast.prework_source()
    assert gdn_qk_eps.MARKER not in source
    assert gdn_qk_eps.expression("float(DK)") in source


def test_drafter_bits_setting_defaults_to_the_measured_eight_bits(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.delenv("YUNSHU_DRAFT_BITS", raising=False)
    assert settings.get("YUNSHU_DRAFT_BITS") == 8
    monkeypatch.setenv("YUNSHU_DRAFT_BITS", "4")
    assert settings.get("YUNSHU_DRAFT_BITS") == 4
    monkeypatch.setenv("YUNSHU_DRAFT_BITS", "0")
    assert settings.get("YUNSHU_DRAFT_BITS") == 0


def test_private_view_swaps_in_lane_projections_without_touching_the_shared_drafter():
    import mlx.nn as nn

    class Quant(nn.Module):
        pass

    class Lane(nn.Module):
        pass

    class Attn(nn.Module):
        def __init__(self, q):
            super().__init__()
            self.q_proj = q
            self.scale = 3

    class Layer(nn.Module):
        def __init__(self, q):
            super().__init__()
            self.self_attn = Attn(q)

    q = Quant()
    lane = Lane()
    other = Quant()  # not eligible: a plain wrapper copy, same type
    layer = Layer(q)
    layer.self_attn.k_proj = other
    draft = nn.Module()
    draft.layers = [layer]
    draft.embed_tokens = "embed-1"
    bundle = fast.PrivateProjections.__new__(fast.PrivateProjections)
    bundle.bindings = [(None, "q_proj", q, lane)]
    view = bundle.view_of(draft)
    assert view.layers[0].self_attn.q_proj is lane
    assert (
        type(view.layers[0].self_attn.k_proj) is Quant
        and view.layers[0].self_attn.scale == 3
    )
    assert (
        layer.self_attn.q_proj is q and draft.layers[0] is layer
    )  # shared drafter untouched
    assert view is not draft and view.layers[0] is not layer
    draft.embed_tokens = "embed-2"  # a later bind() to a (re)loaded target
    assert bundle.view_of(draft) is view and view.embed_tokens == "embed-2"


def test_packed_readback_returns_the_same_four_lists():
    import mlx.core as mlx

    target = mlx.array([[5, 6, 7, 248000]], dtype=mlx.uint32)
    window = mlx.array([[1, 2, 3, 4]], dtype=mlx.int32)
    parents = mlx.array([-1, 0, 0, 1], dtype=mlx.int32)
    ranks = mlx.array([0, 2, 1, 3], dtype=mlx.int32)
    for r in (ranks, None):
        packed = fast.pack_readback(target, window, parents, r)
        t, w, p, rk = fast.unpack_readback(
            packed.tolist(), target.size, window.size, parents.size, r is not None
        )
        assert t == target.reshape(-1).tolist() and w == window.reshape(-1).tolist()
        assert p == parents.tolist() and rk == (None if r is None else r.tolist())
