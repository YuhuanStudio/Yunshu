"""kv.install / kv.supports follow the registered attention patchers, not a family name."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.blocks import kv


class GatedAttn:
    pass


class PlainQwen3Attn:
    pass


def _model(*attn_classes):
    layers = [SimpleNamespace(self_attn=c()) for c in attn_classes]
    layers.append(SimpleNamespace(linear_attn=object()))
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


@pytest.fixture(autouse=True)
def _clean():
    saved = (list(kv._PATCHERS), dict(kv._STATE))
    kv._PATCHERS.clear()
    kv._STATE["patched"] = set()
    yield
    kv._PATCHERS[:] = saved[0]
    kv._STATE.clear()
    kv._STATE.update(saved[1])


def test_install_binds_each_instance_and_supports_follows():
    calls = []
    kv.register_attention_patcher(lambda c: c is GatedAttn, calls.append)
    m = _model(GatedAttn, GatedAttn)
    assert kv.install(m) is True
    assert calls == [layer.self_attn for layer in m.model.layers[:-1]]
    assert kv._STATE["patched"] == {GatedAttn}
    assert kv.supports(m) is True


def test_unpatched_class_makes_supports_false():
    kv.register_attention_patcher(lambda c: c is GatedAttn, lambda c: None)
    m = _model(GatedAttn, PlainQwen3Attn)
    kv.install(m)
    assert kv._STATE["patched"] == {GatedAttn}
    assert kv.supports(m) is False


def test_no_attention_layer_is_unsupported():
    kv.register_attention_patcher(lambda c: True, lambda c: None)
    assert kv.supports(SimpleNamespace(model=SimpleNamespace(layers=[]))) is False


def test_verify_patch_runs_once_per_model():
    seen = []
    kv.register_attention_patcher(
        lambda c: c is GatedAttn, lambda c: None, verify_patch_fn=seen.append
    )
    a, b = _model(GatedAttn, GatedAttn), _model(GatedAttn)
    kv.install(a)
    kv.install(b)
    assert seen == [a, b]


def test_qwen35_matcher_is_exact():
    from yunshu_engine.arch.qwen35.hooks import _is_qwen35_attention

    good = type(
        "Qwen3_5Attention", (), {"__module__": "mlx_vlm.models.qwen3_5.language"}
    )
    plain = type("Attention", (), {"__module__": "mlx_lm.models.qwen3"})
    assert _is_qwen35_attention(good) and not _is_qwen35_attention(plain)
