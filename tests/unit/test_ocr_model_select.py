"""the /v1/ocr endpoint had the wrong-model keystone, unswept.

(1) It grabbed the FIRST loaded OCREngine (and first loaded VLM fallback), ignoring the
    requested `model` — with two OCR models loaded, a request for B was served by A.
(2) check_model_access(model) at the top is a no-op when `model` is empty (the default),
    and the resolved engine was never re-checked → a model-scoped key could OCR through a
    model it cannot access by omitting `model`. Now: select by model_id, and re-check the
    RESOLVED model against the key's scope (both the OCREngine and VLM-fallback paths)."""

from __future__ import annotations

import os
import types

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry


class _FakeOCR:
    """Stands in for OCREngine; returns a marker text identifying itself."""

    def __init__(self, tag):
        self.tag = tag

    async def extract_text(self, path, language=None, task="text", cancel_event=None):
        return {
            "text": f"from-{self.tag}",
            "confidence": 1.0,
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }


def _entry(model_id, engine):
    return types.SimpleNamespace(model_id=model_id, engine=engine, is_loaded=True)


@pytest.fixture
def _client(monkeypatch):
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from yunshu_engine.ocr_engine import OCREngine

    a = OCREngine.__new__(OCREngine)
    b = OCREngine.__new__(OCREngine)
    # graft the marker behavior onto the bare instances
    a.extract_text = _FakeOCR("modelA").extract_text
    b.extract_text = _FakeOCR("modelB").extract_text
    mgr = types.SimpleNamespace(
        list_entries=lambda: [_entry("ocr-A", a), _entry("ocr-B", b)],
    )
    monkeypatch.setattr(registry(), "model_manager", mgr)
    from yunshu_gateway.main import create_app

    yield TestClient(create_app(), raise_server_exceptions=False)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def test_ocr_serves_requested_model_not_first(_client):
    resp = _client.post(
        "/v1/ocr",
        data={"model": "ocr-B", "task": "text"},
        files={
            "file": (
                "x.png",
                __import__("base64").b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
                ),
                "image/png",
            )
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["text"] == "from-modelB"  # NOT from-modelA (the first entry)


def test_ocr_empty_model_falls_back_to_first(_client):
    resp = _client.post(
        "/v1/ocr",
        data={"task": "text"},
        files={
            "file": (
                "x.png",
                __import__("base64").b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
                ),
                "image/png",
            )
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["text"] == "from-modelA"  # first-of-type when no model named


_PNG = __import__("base64").b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _recording_access(monkeypatch) -> list:
    """Record every model id the route checks against the key's scope."""
    from yunshu_gateway.routers import models

    checked: list = []
    monkeypatch.setattr(models, "check_model_access", lambda _r, m: checked.append(m))
    return checked


def test_ocr_engine_path_rechecks_the_resolved_model(_client, monkeypatch):
    """With no `model` named the top-of-handler check sees an empty id; the engine the route picked is
    checked again by its own id (a scoped key must not reach a model by omitting the field)."""
    checked = _recording_access(monkeypatch)
    resp = _client.post(
        "/v1/ocr", data={"task": "text"}, files={"file": ("x.png", _PNG, "image/png")}
    )
    assert resp.status_code == 200, resp.text
    assert "ocr-A" in checked


def test_vlm_fallback_path_rechecks_the_resolved_model(monkeypatch):
    from tests.support.engine_stub import loaded_engine, result
    from yunshu_engine.model_manager import ModelType

    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    try:
        engine = loaded_engine("vlm-1")
        engine._has_vision = True  # a text-only load is not an OCR fallback

        async def generate(**kw):
            return result("from-vlm", prompt_tokens=5, completion_tokens=2)

        monkeypatch.setattr(engine, "generate", generate)
        entry = types.SimpleNamespace(
            model_id="vlm-1", engine=engine, is_loaded=True, model_type=ModelType.VLM
        )
        monkeypatch.setattr(
            registry(),
            "model_manager",
            types.SimpleNamespace(list_entries=lambda: [entry]),
        )
        checked = _recording_access(monkeypatch)
        from yunshu_gateway.main import create_app

        resp = TestClient(create_app(), raise_server_exceptions=False).post(
            "/v1/ocr",
            data={"task": "text"},
            files={"file": ("x.png", _PNG, "image/png")},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["text"] == "from-vlm"
        assert "vlm-1" in checked
    finally:
        os.environ.pop("YUNSHU_AUTH_DISABLED", None)
