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
