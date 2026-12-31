"""The built-in picture tool: it changes the conversation's picture, loads a picture model when none is loaded, and
says why nothing was drawn."""

import asyncio
import base64

import pytest

from yunshu_gateway import media_service
from yunshu_gateway.server_tools.runtime import ServerToolDef, ServerToolRuntime

_PNG = b"\x89PNG fake"
_SENT = base64.b64encode(b"source picture").decode()


class _Engine:
    edit_mode = "image_to_image"
    default_steps = 4

    def __init__(self):
        self.asked: list = []

    async def generate_image(self, **kw):
        self.asked.append(kw)
        return _PNG

    async def generate(self, **kw):
        self.asked.append(kw)
        return [_PNG]


def _run(monkeypatch, args, items=(), engine=None, spec=None, error=None):
    engine = engine or _Engine()

    async def engines(registry, model):
        if error:
            raise error
        yield engine

    monkeypatch.setattr(media_service, "_engines", engines)
    tool = ServerToolDef(
        "image_generation", "image_generation", "", {}, spec=spec or {}
    )
    rt = ServerToolRuntime([tool], engines=object())
    rt.note_messages(list(items))
    return asyncio.run(rt._image(tool, args)), engine


_USER = {
    "role": "user",
    "content": [{"type": "input_image", "image_url": f"data:image/png;base64,{_SENT}"}],
}


def test_an_edit_takes_the_picture_of_the_conversation_and_is_honest_about_it(
    monkeypatch,
):
    out, engine = _run(monkeypatch, {"prompt": "greener", "edit": True}, [_USER])
    assert engine.asked[0]["image"] == b"source picture"
    assert out.edited and "may not have made the change" in out.text


def test_without_edit_the_tool_draws_and_an_edit_without_a_picture_says_so(
    monkeypatch,
):
    out, engine = _run(monkeypatch, {"prompt": "a fox"}, [_USER])
    assert "image" not in engine.asked[0] and not out.edited
    out, engine = _run(monkeypatch, {"prompt": "greener", "edit": True})
    assert out.is_error and out.error_code == "no_source_image" and not engine.asked


def test_the_reason_of_a_failure_reaches_the_caller(monkeypatch):
    out, _ = _run(monkeypatch, {"prompt": "x"}, error=MemoryError("needs 9 GiB more"))
    assert out.error_code == "insufficient_memory"
    assert "needs 9 GiB more" in out.text and "do not say it was done" in out.text


@pytest.mark.parametrize("model", [None, "SeedVR2-3B-mflux-8bit", "missing-model"])
def test_an_upscaler_is_not_loaded_to_look_for_a_picture_model(
    monkeypatch, tmp_path, model
):
    from types import SimpleNamespace

    from yunshu_gateway.routers import _api_common

    loaded = []

    async def load(manager, name):
        loaded.append(name)
        return _Engine()

    def entry(model_id):
        folder = tmp_path / model_id
        folder.mkdir()
        return SimpleNamespace(
            model_id=model_id,
            model_path=str(folder),
            model_type=SimpleNamespace(name="IMAGE_GEN"),
            is_loaded=False,
            engine=None,
        )

    entries = [entry("SeedVR2-3B-mflux-8bit"), entry("Z-Image-Turbo-mflux-4bit")]
    registry = SimpleNamespace(
        model_manager=SimpleNamespace(list_entries=lambda: entries),
        get_engine=lambda: None,
    )
    monkeypatch.setattr(_api_common, "load_media_engine", load)

    async def first():
        async for found in media_service._engines(registry, model):
            return found

    assert (asyncio.run(first()) is not None) == (model is None)
    assert loaded == (["Z-Image-Turbo-mflux-4bit"] if model is None else [])
