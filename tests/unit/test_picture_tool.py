"""The built-in picture tool: it changes the conversation's picture, loads a picture model when none is loaded, and
says why nothing was drawn."""

import asyncio
import base64

from yunshu_gateway import picture_service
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

    monkeypatch.setattr(picture_service, "_engines", engines)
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
