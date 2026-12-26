"""The packed load gate explains and counts a structural refusal."""

from types import SimpleNamespace

from yunshu_engine import engagement, fallbacks
from yunshu_engine.arch.qwen35 import forward
from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks


def test_unknown_decoder_is_reported_and_counted(caplog):
    engagement.reset()
    fallbacks.reset()
    lm = SimpleNamespace(model=SimpleNamespace())
    assert "decoder class" in forward.unsupported_reason(lm)
    assert not Qwen35Hooks().wants_round_driver(lm)
    assert "decoder class" in caplog.text
    assert fallbacks.counts()["qwen35_packed_structure"]["count"] == 1
    assert engagement.snapshot()["qwen35_packed_structure_refused"]["count"] == 1


def test_unknown_mlp_identifies_layer(monkeypatch, caplog):
    from mlx_vlm.models.qwen3_5 import language

    class Decoder:
        layers = [SimpleNamespace(mlp=SimpleNamespace())]

    monkeypatch.setattr(language, "Qwen3_5Model", Decoder)
    fallbacks.reset()
    assert not Qwen35Hooks().wants_round_driver(SimpleNamespace(model=Decoder()))
    assert "layer 0 mlp" in caplog.text
