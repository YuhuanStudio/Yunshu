"""rerank=ane: the cross-encoder scores through the native ANE backend on the dedicated worker (a fake backend here)."""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

from yunshu_engine import scoring_engine
from yunshu_engine.ane import small_models


class _Backend:
    def __init__(self):
        self.calls = []
        self.threads = set()

    def score_pairs(self, pairs, instruction=None):
        self.calls.append(len(pairs))
        self.threads.add(threading.current_thread().name)
        return [float(len(b)) - 5.0 for _, b in pairs]

    def close(self):
        self.closed = True


def _model_dir(tmp_path, model_type="xlm-roberta"):
    d = tmp_path / "bge-reranker-test"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": ["XLMRobertaForSequenceClassification"],
                "num_labels": 1,
            }
        )
    )
    return str(d)


def _engine(
    monkeypatch,
    tmp_path,
    placement="rerank=ane",
    available=True,
    model_type="xlm-roberta",
):
    monkeypatch.setenv("YUNSHU_AUX_PLACEMENT", placement)
    monkeypatch.setattr(small_models, "available", lambda: available)
    backend = _Backend()
    monkeypatch.setattr(
        small_models, "load_scoring", lambda path, config, kind: backend
    )
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: object()
    )
    return scoring_engine.TextScoringEngine(_model_dir(tmp_path, model_type)), backend


@pytest.mark.usefixtures("without_memory_admission")
def test_ane_placement_scores_on_the_ane_worker_without_the_mlx_thread(
    monkeypatch, tmp_path
):
    eng, backend = _engine(monkeypatch, tmp_path)
    assert eng.placement.device == "ane" and eng.placement.honoured

    async def go():
        await eng.start()
        try:
            return await eng.rerank("q", ["a" * 10, "b" * 3, "c" * 20] * 4)
        finally:
            await eng.stop()

    out = asyncio.run(go())
    assert (
        len(out) == 12 and out[0] > out[1] and 0.0 < out[0] < 1.0
    )  # sigmoid of the logit
    assert backend.calls == [8, 4]  # a few pairs per task
    assert all(t.startswith("aux-ane") for t in backend.threads)
    assert getattr(backend, "closed", False) and not eng.is_loaded


def test_without_the_native_runtime_the_placement_is_refused_with_a_typed_reason(
    monkeypatch, tmp_path
):
    eng, _ = _engine(monkeypatch, tmp_path, available=False)
    assert (
        eng.placement.device == "gpu"
        and eng.placement.reason == "engine_has_no_ane_backend"
    )


def test_a_checkpoint_the_native_path_cannot_run_stays_on_the_gpu(
    monkeypatch, tmp_path
):
    eng, _ = _engine(monkeypatch, tmp_path, model_type="bert")
    assert (
        eng.placement.device == "gpu"
        and eng.placement.reason == "engine_has_no_ane_backend"
    )
