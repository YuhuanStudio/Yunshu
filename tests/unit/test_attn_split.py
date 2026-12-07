"""blocks.attn_split: an owned gated attention runs the split-prefill body with its bits passed in, else the model's own call."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
if not mx.metal.is_available():  # pragma: no cover
    pytest.skip("needs an Apple GPU", allow_module_level=True)

from mlx_vlm.models.cache import KVCache  # noqa: E402
from mlx_vlm.models.qwen3_5.config import TextConfig  # noqa: E402
from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention  # noqa: E402

from yunshu_engine.arch.qwen35 import attn_split
from yunshu_engine.blocks import kv, owned, span  # noqa: E402
from yunshu_engine.kernels import attn_prefill, gdn_prefill  # noqa: E402


def _attention():
    cfg = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=64,
        intermediate_size=64,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_hidden_layers=4,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=100,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        head_dim=32,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
        },
    )
    attn = Qwen3_5Attention(cfg)
    attn.set_dtype(mx.bfloat16)
    return attn


def _lm(attn):
    layer = SimpleNamespace(self_attn=attn)
    return SimpleNamespace(
        model=SimpleNamespace(layers=[layer, SimpleNamespace(linear_attn=object())])
    )


def _bits(a):
    return np.array(a.astype(mx.float32)).view(np.uint32)


@pytest.fixture
def calls(monkeypatch):
    seen = []
    real = attn_prefill.sdpa

    def spy(*args, **kw):
        seen.append((kw.get("split"), kw.get("tail")))
        return real(*args, **kw)

    monkeypatch.setattr(attn_prefill, "sdpa", spy)
    # an earlier test in this xdist worker may have left the wrapper installed: _install would then keep the wrapper as the "stock"
    # function and recurse into itself. Put the module's own function back first.
    attn_prefill.uninstall()
    # the stock function (no kernel) on both sides
    monkeypatch.setitem(attn_prefill._STATE, "enabled", False)
    monkeypatch.setitem(attn_prefill._STATE, "stock_fn", None)
    monkeypatch.setitem(attn_prefill._STATE, "installed", False)
    attn_prefill._install()
    yield seen
    attn_prefill.uninstall()


def _run(attn, x, n=0):
    cache = KVCache()
    return attn(x, "causal", cache)


def test_owned_split_body_is_bit_identical_and_gets_its_bits_passed(calls):
    ref_attn = _attention()
    mx.random.seed(3)
    x = (mx.random.normal((1, 24, 64)) * 2).astype(mx.bfloat16)
    ref = _run(ref_attn, x)
    mx.eval(ref)
    got_attn = _attention()
    got_attn.update(ref_attn.parameters())
    assert (
        attn_split.install(
            _lm(got_attn), lambda cls: cls.__name__ == "Qwen3_5Attention"
        )
        == 1
    )
    assert owned.is_owned(got_attn) and type(got_attn).__name__ == "Qwen3_5Attention"
    for tail in (False, True):
        scope = gdn_prefill.tail_scope if tail else gdn_prefill.prefill_scope
        calls.clear()
        with scope(True):
            out = _run(got_attn, x)
        mx.eval(out)
        # the block read split / tail once and passed them
        assert calls == [(True, tail)]
        assert np.array_equal(_bits(out), _bits(ref))
    owned.release_all()
    assert not owned.is_owned(got_attn)


def test_everything_outside_a_split_segment_is_the_models_own_call(calls):
    attn = _attention()
    attn_split.install(_lm(attn), lambda cls: cls.__name__ == "Qwen3_5Attention")
    x = mx.ones((1, 4, 64), dtype=mx.bfloat16)
    # not split: super().__call__, the module function's own read (tail None, split False)
    ref = _run(attn, x)
    mx.eval(ref)
    assert calls == [(False, None)]
    calls.clear()
    with span.split_scope(True):
        kv.set_dense_lane(True)
        try:
            out = _run(attn, x)
        finally:
            kv.set_dense_lane(False)
        mx.eval(out)
    # dense lane: the model's own call (module function reads tail itself), not the block's bits
    assert [c[1] for c in calls] == [None]
    owned.release_all()


def test_install_skips_other_attention_classes_and_is_idempotent():
    attn = _attention()
    assert attn_split.install(_lm(attn), lambda cls: False) == 0
    assert not owned.is_owned(attn)
    assert attn_split.install(_lm(attn), lambda cls: True) == 1
    assert attn_split.install(_lm(attn), lambda cls: True) == 1
    assert "__call__" not in type(attn).__dict__
    assert owned.release_all() == 1
