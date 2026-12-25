"""Requests with a large picture are read without a long stop (B-588), and read as before: every helper of ``big_text``
gives what the plain call gives, errors included."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os

import pytest

from yunshu_common import big_text as bt
from yunshu_engine import orphan_adoption
from yunshu_gateway.middleware import tool_reasoning
from yunshu_gateway.wire.parsers import anthropic_messages
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessage

PIC = base64.b64encode(bytes(range(256)) * 1200).decode()  # 400 KB
URL = "data:image/png;base64," + PIC
HOLE = "x" * 300_000


def _outcome(call, *args):
    try:
        return call(*args)
    except ValueError as exc:
        return type(exc), str(exc)


BODIES = {
    "picture": json.dumps({"a": [{"url": URL}, {"url": PIC}], "b": 'c"\\d é'}),
    "same twice": json.dumps([PIC, PIC, {"k": PIC}]),
    "alone": json.dumps(PIC),
    "small": json.dumps({"a": 1}),
    "text with escapes": json.dumps({"a": "line\n" * 100_000}),
    "not ascii": json.dumps({"a": "é" * 200_000, "b": PIC}, ensure_ascii=False),
    "after an escaped quote": '{"a": "say \\"' + HOLE + '", "b": 1}',
    "after an escaped backslash": '{"a": "\\\\", "b": "' + HOLE + '"}',
    "numbers": '{"a": "b", "ids": [' + "1, " * 200_000 + '1], "c": "' + HOLE + '"}',
    "a long key": '{"' + HOLE + '": 1, "b": "' + HOLE + '"}',
    "a key twice": '{"a": "' + HOLE + '", "a": "' + HOLE + 'y"}',
    "control character": '{"a": "' + HOLE + "\n" + HOLE + '"}',
    "delete character": '{"a": "' + HOLE + "\x7f" + '"}',
    "no end": '{"a": "' + HOLE,
    "no closing brace": '{"a": "' + HOLE + '"',
    "bare": '{"a": ' + HOLE + '"b": "c"}',
    "space": '{"a": "b",' + " " * 300_000 + '"c": "' + HOLE + '"}',
    "nothing but it": HOLE,
}


@pytest.mark.parametrize("name", BODIES)
@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig", "utf-16"])
def test_a_body_is_parsed_as_json_does(name, codec):
    raw = BODIES[name].encode(codec)
    outline = bt.Outline(raw)
    assert _outcome(outline.parse) == _outcome(json.loads, raw)
    for marker in (b'"b"', b'"url"', b"\\u", b'\\"', b'"tools"'):
        assert (marker in outline.skeleton) == (marker in raw)


def test_long_strings_are_out_of_the_outline_and_shared_between_parses():
    outline = bt.Outline(BODIES["picture"].encode())
    assert len(outline.skeleton) < 1000
    one, two = outline.parse(), outline.parse()
    assert one is not two and one["a"][0]["url"] is two["a"][0]["url"]


@pytest.mark.parametrize("name", BODIES)
def test_a_body_is_written_as_json_does(name):
    try:
        value = json.loads(BODIES[name], strict=False)
    except ValueError:
        value = BODIES[name]
    assert bt.dump_body(value) == json.dumps(value).encode()


def test_the_size_of_a_stored_reply_is_that_of_its_json():
    for value in ({"a": [1, "é", {"b": URL}]}, {"a": "é" * 50_000, "c": object}):
        text = json.dumps(value, default=str, ensure_ascii=False, separators=(",", ":"))
        assert bt.json_size(value) == len(text.encode())


@pytest.mark.parametrize("n", [0, 1, bt._PIECE - 1, bt._PIECE, bt._PIECE + 5])
@pytest.mark.parametrize(
    "spoil",
    [
        lambda s: s,
        lambda s: s.encode(),
        lambda s: s.rstrip("="),
        lambda s: s[:9] + "\n" + s[9:],
        lambda s: s[:8] + "==" + s[8:],
        lambda s: s[: bt._PIECE - 1] + "=" + s[bt._PIECE :],
        lambda s: s + "\n",
        lambda s: s.replace("/", "_"),
        lambda s: s + "é",
    ],
)
def test_base64_is_decoded_as_the_library_does(n, spoil):
    text = spoil(base64.b64encode(os.urandom(n)).decode())
    want, got = _outcome(base64.b64decode, text), _outcome(bt.decode_base64, text)
    assert got == want


def test_short_and_long_agree_that_bad_padding_is_an_error():
    with pytest.raises(binascii.Error):
        bt.decode_base64("A" * (2 * bt._PIECE + 1))


def _messages(*urls):
    parts = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
    return [{"role": "user", "content": [*parts, {"type": "text", "text": "what"}]}]


def test_the_key_of_a_request_still_tells_pictures_apart():
    def key(messages, params=None):
        return orphan_adoption.request_key("m", bt.compact(messages), params or {})

    other = URL[:-9] + "AAAAAAAAA"
    plain = _messages("https://x/y.png")
    assert bt.compact(plain) is plain
    copy = json.loads(json.dumps(_messages(URL, other)))
    assert key(_messages(URL, other)) == key(copy)
    keys = [
        key(_messages(URL)),
        key(_messages(other)),
        key(_messages(URL, other)),
        key(_messages(other, URL)),
        key(_messages(URL, "")),
        key(_messages("", URL)),
        key(_messages(URL), {"seed": 1}),
    ]
    assert len(set(keys)) == len(keys)
    # a request cannot spell out what stands for a picture: the name of it is made up by each process
    assert "\0" in next(iter(bt.compact(URL)))


def test_a_conversation_goes_on_past_its_picture():
    asked = [{"role": "system", "content": "s"}, *_messages(URL)]
    goes_on = [*asked, {"role": "assistant", "content": "a cat"}]
    old = orphan_adoption.history_of("m", bt.compact(asked))
    new = orphan_adoption.history_of("m", bt.compact(goes_on))
    assert sum(map(len, new)) < 2000
    assert orphan_adoption.superseded(old, new)


def test_a_lot_of_text_is_hashed_off_the_loop(monkeypatch):
    threads = []
    real = asyncio.to_thread

    async def spy(fn, *args):
        threads.append(fn)
        return await real(fn, *args)

    monkeypatch.setattr(asyncio, "to_thread", spy)
    small, large = _messages(URL), _messages(URL * 4)
    assert asyncio.run(bt.compacted(small)) == bt.compact(small) and not threads
    assert asyncio.run(bt.compacted(large)) == bt.compact(large) and len(threads) == 1


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_the_reasoning_of_a_tool_round_comes_back_beside_a_picture(path):
    """Kept with the reply, put back into the next request of the same conversation, not into one with another picture."""
    seen = []
    chat = path != "/v1/messages"
    call = {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    use = {"type": "tool_use", "id": "1", "name": "f", "input": {}}
    if chat:
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        reply = {"choices": [{"message": {**message, "reasoning_content": "why"}}]}
    else:
        message = {"role": "assistant", "content": [use]}
        thought = {"type": "thinking", "thinking": "why"}
        reply = {"stop_reason": "tool_use", "content": [thought, use]}

    async def app(scope, receive, send):
        seen.append(json.loads((await receive())["body"]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": json.dumps(reply).encode()})

    layer = tool_reasoning.ToolReasoningMiddleware(app)

    def ask(messages):
        body = json.dumps(
            {"model": "m", "tools": [{"name": "f"}], "messages": messages}
        )
        scope = {"type": "http", "method": "POST", "path": path, "headers": []}

        async def receive():
            return {"type": "http.request", "body": body.encode(), "more_body": False}

        async def send(_):
            pass

        asyncio.run(layer(scope, receive, send))
        return seen[-1]["messages"]

    first, other = _messages(URL * 4), _messages(URL * 4 + "AAAA")
    assert ask(first) == first
    assert "why" in json.dumps(ask([*first, message])[1])
    assert "why" not in json.dumps(ask([*other, message])[1])


def test_a_picture_staged_for_a_request_that_went_away_is_removed(monkeypatch):
    staged: list[str] = []
    real = anthropic_messages.stage_media_file

    def slow(suffix):
        import time

        time.sleep(0.2)
        file = real(suffix)
        staged.append(file.name)
        return file

    monkeypatch.setattr(anthropic_messages, "stage_media_file", slow)
    source = {"type": "base64", "media_type": "image/png", "data": PIC}
    message = AnthropicMessage(
        role="user", content=[{"type": "image", "source": source}]
    )

    async def main():
        job = asyncio.ensure_future(
            anthropic_messages.convert_off_loop([message], has_images=True)
        )
        await asyncio.sleep(0.05)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job

    asyncio.run(main())
    assert len(staged) == 1 and not os.path.exists(staged[0])


@pytest.mark.parametrize("path", ["chat/completions", "messages", "responses"])
@pytest.mark.parametrize(
    "beside",
    ["", '"tools": [{"type": "function"}], ', '"user": "\\ud83d", '],
    ids=["the route", "tool reasoning", "surrogate guard"],
)
def test_a_body_nested_too_deep_is_the_clients_error(monkeypatch, path, beside):
    """json.loads gives up on it with a RecursionError, which is no ValueError. Each layer that parses leaves it to the route."""
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    deep = "[" * 200_000 + "]" * 200_000
    body = f'{{"model": "x", {beside}"messages": {deep}, "input": {deep}}}'
    client = TestClient(create_app(), raise_server_exceptions=False)
    reply = client.post(
        f"/v1/{path}", content=body, headers={"content-type": "application/json"}
    )
    assert reply.status_code == 400, reply.text[:300]
