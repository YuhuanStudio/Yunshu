"""A media model that fails to load says why; only an unknown model is "not found" (B-021)."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from yunshu_engine.exceptions import ModelLoadError, ServingPausedError
from yunshu_gateway.routers._api_common import load_media_engine


class _Manager:
    def __init__(self, exc, registered=True):
        self.exc, self.registered = exc, registered

    async def get_engine(self, model):
        raise self.exc

    def get_entry(self, model):
        return object() if self.registered else None


def _load(manager):
    return asyncio.run(load_media_engine(manager, "m"))


def test_an_unknown_model_is_none():
    assert _load(_Manager(KeyError("m"), registered=False)) is None


@pytest.mark.parametrize(
    ("exc", "status", "text"),
    [
        (MemoryError("Cannot free enough memory"), 507, "Cannot free enough memory"),
        (ModelLoadError("needs mflux"), 503, "needs mflux"),
        (ImportError("No module named 'misaki'"), 503, "misaki"),
        (RuntimeError("/private/path broke"), 503, "RuntimeError"),
        (KeyError("weight"), 503, "KeyError"),
    ],
)
def test_a_failed_load_is_not_not_found(exc, status, text):
    with pytest.raises(HTTPException) as got:
        _load(_Manager(exc))
    assert got.value.status_code == status and text in got.value.detail
    assert "/private/path" not in got.value.detail


def test_paused_serving_keeps_its_own_handler():
    with pytest.raises(ServingPausedError):
        _load(_Manager(ServingPausedError("window")))


def test_a_chat_request_for_a_model_that_cannot_fit_is_507(gateway_registry):
    """The chat preflight kept the text of a failed load and threw the exception away, so its
    "it never fits" branch could not be reached and every failed load answered 503 — a "try
    again" for a model that has no room on this machine at any moment."""
    from types import SimpleNamespace

    from tests.support.gateway_registry import fake_request
    from yunshu_engine.model_manager import ModelType
    from yunshu_gateway.routers.chat import _prepare_vlm_chat
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    manager = SimpleNamespace(
        list_entries=lambda: [
            SimpleNamespace(
                is_loaded=False,
                model_id="m",
                model_type=ModelType.VLM,
                engine=None,
            )
        ],
        resolve_model_id=lambda name: "m",
    )

    async def never(event_name):
        raise MemoryError("needs 9.3 GiB, 9.2 are available")

    manager.get_engine = never
    gateway_registry.model_manager = manager
    messages = [{"role": "user", "content": "hi"}]
    req = ChatCompletionRequest(model="m", messages=messages)

    with pytest.raises(HTTPException) as got:
        asyncio.run(_prepare_vlm_chat(req, messages, fake_request()))
    assert got.value.status_code == 507
    assert "needs 9.3 GiB" in got.value.detail
