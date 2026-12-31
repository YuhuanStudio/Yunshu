"""Native speech finds a model the manager loaded, not only the pinned one (B-078)."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from yunshu_gateway.routers import omni


def _engine(talker=True):
    return SimpleNamespace(
        hf_model=SimpleNamespace(has_talker=talker),
        processor=object(),
        _batch_runner=object(),
    )


def _registry(entries, leased):
    class _Manager:
        def list_entries(self):
            return entries

        def get_entry(self, model_id):
            return next((e for e in entries if e.model_id == model_id), None)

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
    monkeypatch.setattr(omni, "_omni_source", None)


def test_a_loaded_manager_model_with_a_talker_is_used_and_leased():
    speaking, leased = _engine(), []
    reg = _registry(
        [_entry("chat", _engine(talker=False)), _entry("omni", speaking)], leased
    )
    eng = omni.get_omni_engine(reg)
    assert eng.model is speaking.hf_model and eng._runner is speaking._batch_runner

    async def turn():
        async with eng._lease():
            pass

    asyncio.run(turn())
    assert leased == ["omni"]


def test_a_reloaded_model_replaces_the_held_one():
    entries = [_entry("omni", _engine())]
    reg = _registry(entries, [])
    first = omni.get_omni_engine(reg)
    entries[0] = _entry("omni", _engine())
    assert omni.get_omni_engine(reg).model is not first.model


def test_nothing_loaded_that_speaks_is_still_a_503():
    from fastapi import HTTPException

    reg = _registry([_entry("omni", _engine(), loaded=False)], [])
    with pytest.raises(HTTPException) as got:
        omni.get_omni_engine(reg)
    assert got.value.status_code == 503


def test_an_unloaded_model_is_let_go_at_once_and_not_served_again():
    import gc
    import weakref

    from fastapi import HTTPException

    from yunshu_engine.model_manager import notify_state_change

    class _Model:
        has_talker = True

    speaking = _engine()
    speaking.hf_model = _Model()
    ref = weakref.ref(speaking.hf_model)
    entry = _entry("omni", speaking)
    reg = _registry([entry], [])
    held = omni.get_omni_engine(reg)  # a session may keep the object past the reply

    entry.is_loaded, entry.engine = False, None
    del speaking
    notify_state_change()  # what the manager does at an unload
    gc.collect()
    assert ref() is None and held.model is None
    with pytest.raises(HTTPException) as got:
        omni.get_omni_engine(reg)
    assert got.value.status_code == 503


def test_unloading_an_earlier_speaker_releases_a_session_that_kept_it():
    import weakref

    from yunshu_engine.model_manager import notify_state_change

    class Model:
        has_talker = True

    first, second = _engine(), _engine()
    first.hf_model = Model()
    ref = weakref.ref(first.hf_model)
    entries = [_entry("first", first), _entry("second", second)]
    reg = _registry(entries, [])
    held = omni.get_omni_engine(reg, served=first, model_id="first")
    current = omni.get_omni_engine(reg, served=second, model_id="second")
    entries[0].is_loaded, entries[0].engine = False, None
    del first
    notify_state_change()
    assert ref() is None and held.model is None
    assert current.model is second.hf_model


def test_a_manager_speaker_does_not_claim_a_later_pinned_speaker():
    from yunshu_engine.model_manager import notify_state_change

    first, pinned = _engine(), _engine()
    entry = _entry("first", first)
    reg = _registry([entry], [])
    omni.get_omni_engine(reg)
    current = omni.get_omni_engine(reg, served=pinned)
    entry.is_loaded = False
    notify_state_change()
    assert current.model is pinned.hf_model
