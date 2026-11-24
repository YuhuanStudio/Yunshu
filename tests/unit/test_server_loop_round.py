"""The Anthropic server-tool loop drives the round pipeline's encoder; it does not re-parse an inner SSE stream."""

from __future__ import annotations

import asyncio

from yunshu_gateway.routers import anthropic
from yunshu_gateway.server_tools import anthropic_loop
from yunshu_gateway.wire.rounds import Round, RoundMeta


class _Events:
    def __init__(self, items, boom=None):
        self.items, self.boom, self.state = items, boom, object()
        self.closed = False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for i in self.items:
            yield i
        if self.boom:
            raise self.boom

    async def aclose(self):
        self.closed = True


class _Encoder:
    def __init__(self):
        self.aborted = False

    def feed(self, ev, st):
        return [{"type": "content_block_delta", "index": 0, "delta": {"text": ev}}]

    def finish(self, st):
        return [{"type": "message_delta", "delta": {"stop_reason": "end_turn"}}]

    def close_open(self):
        return []

    def abort(self):
        self.aborted = True
        return [{"type": "content_block_stop", "index": 0}]


def _install(monkeypatch, events, enc, closed):
    async def fake_round(req, request):
        return Round(
            events=events,
            encoder=enc,
            meta=RoundMeta("m", "msg_x"),
            _close=lambda: closed.append(1),
        )

    monkeypatch.setattr(anthropic, "anthropic_round", fake_round)


def _collect(stream):
    async def run():
        return [(n, e) async for n, e in stream]

    return asyncio.run(run())


def test_round_events_are_encoder_dicts_and_the_round_is_released(monkeypatch):
    closed, enc, ev = [], _Encoder(), _Events(["a", "b"])
    _install(monkeypatch, ev, enc, closed)

    async def go():
        stream = await anthropic_loop.engine_round(object(), None)
        return [(n, e) async for n, e in stream]

    got = asyncio.run(go())
    kinds = [n for n, _ in got if n != "__comment__"]
    assert kinds == ["content_block_delta", "content_block_delta", "message_delta"]
    assert any(n == "__comment__" for n, _ in got)  # the keep-alive comment survives
    assert closed == [1] and ev.closed  # released as soon as the round ends


def test_a_failing_round_is_aborted_and_reported_as_an_error_event(monkeypatch):
    closed, enc, ev = [], _Encoder(), _Events(["a"], boom=RuntimeError("secret detail"))
    _install(monkeypatch, ev, enc, closed)

    async def go():
        stream = await anthropic_loop.engine_round(object(), None)
        return [(n, e) async for n, e in stream]

    got = asyncio.run(go())
    assert enc.aborted
    err = [e for n, e in got if n == "error"]
    assert err and err[0]["error"]["message"] == "Internal server error"
    assert closed == [1]


class _RespEncoder:
    def __init__(self):
        self.aborted = None

    def start(self):
        return [{"type": "response.created"}]

    def feed(self, ev, st):
        return [{"type": "response.output_text.delta", "delta": ev}]

    def finish(self, st):
        return [{"type": "response.completed", "response": {"usage": {}}}]

    def abort(self, code, message):
        self.aborted = (code, message)
        return [
            {
                "type": "response.failed",
                "response": {"error": {"code": code, "message": message}},
            }
        ]


def test_responses_round_completes_the_response_and_releases(monkeypatch):
    from yunshu_gateway.routers import responses
    from yunshu_gateway.server_tools import responses_loop

    closed, done = [], []
    ev = _Events(["x"])

    async def fake_round(req, request):
        return Round(
            events=ev,
            encoder=_RespEncoder(),
            meta=RoundMeta("m", "resp_x"),
            _close=lambda: closed.append(1),
            _complete=lambda: done.append(1),
        )

    monkeypatch.setattr(responses, "responses_round", fake_round)

    async def go():
        stream = await responses_loop.engine_round(object(), None)
        return [(n, e) async for n, e in stream]

    got = asyncio.run(go())
    kinds = [n for n, _ in got if n != "__comment__"]
    assert kinds == [
        "response.created",
        "response.output_text.delta",
        "response.completed",
    ]
    assert done == [1] and closed == [1]


def test_responses_round_failure_becomes_a_failed_event(monkeypatch):
    from yunshu_gateway.routers import responses
    from yunshu_gateway.server_tools import responses_loop

    enc, closed = _RespEncoder(), []

    async def fake_round(req, request):
        return Round(
            events=_Events(["x"], boom=RuntimeError("secret")),
            encoder=enc,
            meta=RoundMeta("m", "resp_x"),
            _close=lambda: closed.append(1),
        )

    monkeypatch.setattr(responses, "responses_round", fake_round)

    async def go():
        stream = await responses_loop.engine_round(object(), None)
        return [(n, e) async for n, e in stream]

    got = asyncio.run(go())
    assert enc.aborted == ("server_error", "Internal server error")
    assert got[-1][0] == "response.failed" and closed == [1]
