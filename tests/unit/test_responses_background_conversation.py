"""`background: true` with `conversation`: the reply is written back into the conversation."""

from __future__ import annotations

import asyncio

import pytest

from yunshu_gateway import conversations_store as cs

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import FakeEngine, Script, asgi_call, running_app


@pytest.fixture
def conversations(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_CONVERSATIONS_DIR", str(tmp_path / "convs"))
    cs.reset_store()
    yield
    cs.reset_store()


async def _texts(app, cid):
    r = await asgi_call(app, "GET", f"/v1/conversations/{cid}/items")
    return [
        (i["role"], i["content"][0]["text"])
        for i in sorted(r.json()["data"], key=lambda i: i.get("created_at", 0))
        if i["type"] == "message"
    ]


@pytest.mark.parametrize("stream", [False, True])
async def test_a_background_reply_reaches_the_conversation(
    make_app,  # noqa: F811
    conversations,
    stream,
):
    eng = FakeEngine(Script.ok("the ", "answer"))
    app = make_app(eng)
    async with running_app(app):
        seed = {"items": [{"role": "user", "content": "earlier"}]}
        cid = (await asgi_call(app, "POST", "/v1/conversations", seed)).json()["id"]
        r = await asgi_call(
            app,
            "POST",
            "/v1/responses",
            {
                "model": "m",
                "input": "next",
                "conversation": cid,
                "background": True,
                "stream": stream,
                "store": True,
            },
        )
        assert r.status == 200, r.text
        if not stream:
            assert r.json()["conversation"] == {"id": cid}
        for _ in range(200):
            if len(await _texts(app, cid)) == 3:
                break
            await asyncio.sleep(0.01)
        assert sorted(await _texts(app, cid)) == sorted(
            [("user", "earlier"), ("user", "next"), ("assistant", "the answer")]
        )
    # the generation saw the earlier turn
    assert "earlier" in str(
        eng.calls[0]["prompt"] if "prompt" in eng.calls[0] else eng.calls[0]
    )


async def test_a_background_request_for_no_such_conversation_is_refused(
    make_app,  # noqa: F811
    conversations,
):
    app = make_app(FakeEngine())
    async with running_app(app):
        r = await asgi_call(
            app,
            "POST",
            "/v1/responses",
            {
                "model": "m",
                "input": "x",
                "conversation": "conv_nope",
                "background": True,
            },
        )
    assert r.status == 404, r.text
