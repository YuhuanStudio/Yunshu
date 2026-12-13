"""embedding=ane: the embeddings route serves BERT / XLM-R checkpoints from the native ANE service; anything else stays on the GPU with a typed reason."""

from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock

import pytest

from yunshu_engine import aux_executor
from yunshu_engine.ane import native_embed, small_models
from yunshu_gateway.routers.embeddings import _generate_embeddings


class _Svc:
    def __init__(self):
        self.threads, self.calls = set(), []

    def embed(self, texts):
        self.threads.add(threading.current_thread().name)
        self.calls.append(len(texts))
        return [[float(len(t)), 1.0] for t in texts]


def _engine(path):
    e = MagicMock(spec=["embed", "_model_path"])
    e._model_path = str(path)
    e.embed.side_effect = lambda texts: [[0.0, 0.0] for _ in texts]
    return e


def _checkpoint(tmp_path, model_type="bert", pooling=None, arch="BertModel"):
    d = tmp_path / "enc"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps({"model_type": model_type, "architectures": [arch]})
    )
    if pooling:
        (d / "1_Pooling").mkdir()
        (d / "1_Pooling" / "config.json").write_text(json.dumps({pooling: True}))
    return d


@pytest.mark.asyncio
async def test_ane_placement_serves_from_the_native_service_on_the_worker(
    monkeypatch, tmp_path
):
    d = _checkpoint(tmp_path, pooling="pooling_mode_cls_token")
    monkeypatch.setenv("YUNSHU_AUX_PLACEMENT", "embedding=ane")
    monkeypatch.setattr(small_models, "available", lambda: True)
    svc = _Svc()
    monkeypatch.setattr(native_embed, "service_for", lambda path: svc)
    eng = _engine(d)
    out = await _generate_embeddings(eng, ["a" * i for i in range(1, 71)])
    assert len(out) == 70 and out[0] == [1.0, 1.0] and svc.calls == [32, 32, 6]
    assert all(t.startswith("aux-ane") for t in svc.threads)
    eng.embed.assert_not_called()


@pytest.mark.asyncio
async def test_unsupported_checkpoint_stays_on_the_gpu_with_a_typed_reason(
    monkeypatch, tmp_path
):
    d = _checkpoint(tmp_path, model_type="llama", arch="LlamaModel")
    monkeypatch.setenv("YUNSHU_AUX_PLACEMENT", "embedding=ane")
    monkeypatch.setattr(small_models, "available", lambda: True)
    logged = []
    monkeypatch.setattr(aux_executor, "log_placement", logged.append)
    eng = _engine(d)
    out = await _generate_embeddings(eng, ["x", "y"])
    assert out == [[0.0, 0.0], [0.0, 0.0]] and eng.embed.called
    assert (
        logged
        and logged[0].reason == "no_native_program_for_llama"
        and logged[0].device == "gpu"
    )


@pytest.mark.asyncio
async def test_default_placement_never_touches_the_native_path(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_AUX_PLACEMENT", raising=False)
    monkeypatch.setattr(
        native_embed,
        "service_for",
        lambda path: pytest.fail("native path must stay off"),
    )
    eng = _engine(_checkpoint(tmp_path))
    assert await _generate_embeddings(eng, ["x"]) == [[0.0, 0.0]]


def test_refusal_reasons(monkeypatch, tmp_path):
    monkeypatch.setattr(small_models, "available", lambda: True)
    assert native_embed.refusal(None) == "native_embedding_needs_a_local_checkpoint"
    bert = _checkpoint(tmp_path)
    assert native_embed.refusal(str(bert)) is None
    rr = tmp_path / "rr"
    rr.mkdir()
    (rr / "config.json").write_text(
        json.dumps(
            {
                "model_type": "xlm-roberta",
                "architectures": ["XLMRobertaForSequenceClassification"],
            }
        )
    )
    assert native_embed.refusal(str(rr)) == "no_native_program_for_xlm-roberta"
    monkeypatch.setattr(small_models, "available", lambda: False)
    assert (
        native_embed.refusal(str(bert))
        == "native_ane_needs_apple_silicon_macos_with_clang"
    )
