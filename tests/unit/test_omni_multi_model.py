"""Native speech finds a model the manager loaded, not only the pinned one (B-078)."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from yunshu_gateway.routers import omni


def _engine(talker=True):
    return SimpleNamespace(
        _model=SimpleNamespace(has_talker=talker),
        _processor=object(),
        _batch_runner=object(),
    )


def _registry(entries, leased):
    class _Manager:
        def list_entries(self):
            return entries

        @contextlib.asynccontextmanager
        async def lease(self, model_id):
            leased.append(model_id)
            yield None

    return SimpleNamespace(get_engine=lambda: None, model_manager=_Manager())


def _entry(model_id, engine, loaded=True):
    return SimpleNamespace(model_id=model_id, engine=engine, is_loaded=loaded)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv("YUNSHU_OMNI_MODEL", raising=False)
    monkeypatch.setattr(omni, "_omni_engine", None)


def test_a_loaded_manager_model_with_a_talker_is_used_and_leased():
    speaking, leased = _engine(), []
    reg = _registry(
        [_entry("chat", _engine(talker=False)), _entry("omni", speaking)], leased
    )
    eng = omni._get_omni_engine(reg)
    assert eng.model is speaking._model and eng._runner is speaking._batch_runner

    async def turn():
        async with eng._lease():
            pass

    asyncio.run(turn())
    assert leased == ["omni"]


def test_a_reloaded_model_replaces_the_held_one():
    entries = [_entry("omni", _engine())]
    reg = _registry(entries, [])
    first = omni._get_omni_engine(reg)
    entries[0] = _entry("omni", _engine())
    assert omni._get_omni_engine(reg).model is not first.model


def test_nothing_loaded_that_speaks_is_still_a_503():
    from fastapi import HTTPException

    reg = _registry([_entry("omni", _engine(), loaded=False)], [])
    with pytest.raises(HTTPException) as got:
        omni._get_omni_engine(reg)
    assert got.value.status_code == 503
