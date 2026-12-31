"""A model asked for what it cannot do is refused, and nothing of the models that can is changed by it."""

import asyncio
import types

import pytest
from fastapi import HTTPException


def _registry(entries=()):
    def none():
        raise RuntimeError("no pinned engine")

    return types.SimpleNamespace(
        model_manager=types.SimpleNamespace(list_entries=lambda: list(entries)),
        get_engine=none,
    )


def test_a_text_model_asked_to_speak_leaves_the_voice_engine_alone(monkeypatch):
    from yunshu_gateway.routers import omni

    voice = object()
    monkeypatch.setattr(omni, "_omni_engine", voice)
    monkeypatch.setattr(omni, "_drop_unloaded", lambda: None)
    monkeypatch.setattr(omni, "_speaks", lambda engine: False)
    text = types.SimpleNamespace(hf_model=object(), processor=object())
    with pytest.raises(HTTPException) as e:
        omni.get_omni_engine(_registry(), served=text, model_id="text")
    assert e.value.status_code == 400
    assert omni._omni_engine is voice


def test_a_loaded_upscaler_does_not_hide_a_loaded_picture_model(monkeypatch):
    from yunshu_engine.image_engine import ImageGenEngine
    from yunshu_gateway import media_service

    monkeypatch.setattr(
        media_service, "_upscales", lambda path: path.endswith("upscaler")
    )
    kind = types.SimpleNamespace(name="IMAGE_GEN")
    entries = [
        types.SimpleNamespace(
            model_id=name,
            model_path="/m/" + name,
            is_loaded=True,
            engine=ImageGenEngine.__new__(ImageGenEngine),
            model_type=kind,
        )
        for name in ("upscaler", "painter")
    ]

    async def offered():
        return [e async for e in media_service._engines(_registry(entries), None)]

    assert entries[1].engine in asyncio.run(offered())


def test_spoken_answers_with_web_search_are_refused_not_dropped(monkeypatch):
    from yunshu_gateway.routers import chat
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    async def front(req, request):
        return [{"role": "user", "content": "hi"}], None

    monkeypatch.setattr(chat, "_chat_front", front)
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        web_search_options={},
        modalities=["text", "audio"],
        audio={"voice": "x", "format": "wav"},
    )
    with pytest.raises(HTTPException) as e:
        asyncio.run(chat._create_chat_completion(req, None))
    assert e.value.status_code == 400
