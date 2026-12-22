"""Request classes at the gateway: who is background, who is counted, and what a background client waits out."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from yunshu_common.keys import KeyRecord
from yunshu_engine.request_tracker import (
    RequestTracker,
    current_priority,
    current_request_info,
)
from yunshu_engine.serving.work_scheduler import PRESENCE
from yunshu_gateway import admission, request_class
from yunshu_gateway.request_class import RequestClassMiddleware, post_background
from yunshu_gateway.security.key_store import KeyStore
from yunshu_gateway.security.principal import Principal
from yunshu_gateway.x_yunshu import RequestInfo, YunshuExtensionsMiddleware, registry

CHAT = "/v1/chat/completions"
IMAGE = "/v1/images/generations"


def call(path, *, key_background=False, header=None, during=None):
    """Run one request through the class layer; what the app saw, and the messages sent."""
    seen, sent = {}, []
    info = RequestInfo("r", "POST", path)

    async def app(scope, receive, send):
        seen["priority"] = info.scheduling_priority
        seen["reason"] = info.background_reason
        seen["detached"] = current_priority.get()
        seen["present"] = PRESENCE.interactive_present()
        seen["generation"] = RequestTracker().register("g", "m").priority

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [(b"x-yunshu-class", header.encode())] if header else [],
        "state": {
            "principal": Principal(
                "key", frozenset({"infer"}), "k", "k", background=key_background
            )
        },
    }

    async def main():
        token = current_request_info.set(info)
        try:
            task = asyncio.create_task(
                RequestClassMiddleware(app)(scope, None, send)  # type: ignore[arg-type]
            )
            if during is not None:
                await during(seen)
            await task
        finally:
            current_request_info.reset(token)

    asyncio.run(main())
    assert not PRESENCE.interactive_present()
    return seen, sent


def test_default_is_interactive_and_counted_until_the_response_ends():
    seen, _ = call(CHAT)
    assert (seen["priority"], seen["reason"], seen["present"]) == (0, None, True)


@pytest.mark.parametrize(
    "key_background,header,reason",
    [
        (True, None, "key"),
        (False, "background", "header"),
        (False, " Background ", "header"),
        (True, "interactive", "key"),  # a client can only lower itself
    ],
)
def test_background_by_key_or_header(key_background, header, reason):
    seen, _ = call(CHAT, key_background=key_background, header=header)
    assert (seen["priority"], seen["reason"], seen["present"]) == (-1, reason, False)
    assert seen["detached"] == -1 and seen["generation"] == -1


def test_unknown_class_is_a_client_error():
    seen, sent = call(CHAT, header="low")
    assert seen == {}
    assert sent[0]["status"] == 400
    assert json.loads(sent[1]["body"])["error"]["code"] == "invalid_class"


def test_background_image_request_waits_for_interactive_work():
    async def during(seen):
        held = PRESENCE.enter()
        await asyncio.sleep(0.15)
        assert seen == {}
        held.leave()

    seen, _ = call(IMAGE, header="background", during=during)
    assert seen["present"] is False


def test_detached_generation_keeps_the_class_without_a_request_record():
    """``background: true`` Responses runs clear the request record before they generate."""
    token = current_priority.set(-1)
    try:
        gen = RequestTracker().register("g", "m")
    finally:
        current_priority.reset(token)
    assert gen.priority == -1 and gen.cancel_event.scheduling_priority == -1


@pytest.fixture
def title():
    return json.loads(
        (
            Path(__file__).parents[1] / "fixtures/background/opencode_title.json"
        ).read_text()
    )


@pytest.mark.asyncio
async def test_title_request_stops_counting_as_interactive(title, monkeypatch):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr("asyncio.sleep", sleep)
    info = RequestInfo("t", "POST", CHAT)
    token = current_request_info.set(info)
    try:
        with PRESENCE.enter() as info.presence:
            await admission.lower_title_request({"messages": []})
            assert info.scheduling_priority == 0 and slept == []
            await admission.lower_title_request(title)
            assert info.scheduling_priority == -1
            assert info.background_reason == "opencode_title"
            assert slept == [0.5]
            assert not PRESENCE.interactive_present()
    finally:
        current_request_info.reset(token)


def test_queue_limit_counts_interactive_requests_only(monkeypatch):
    monkeypatch.setenv("YUNSHU_QUEUE_LIMIT", "2")
    background = [
        RequestInfo(str(i), "POST", CHAT, scheduling_priority=-1) for i in range(5)
    ]
    chat = [RequestInfo(f"c{i}", "POST", CHAT) for i in range(2)]
    refuse = YunshuExtensionsMiddleware._refuse
    new = RequestInfo("n", "POST", CHAT)
    monkeypatch.setattr(registry, "active", lambda: [*background, chat[0]])
    assert refuse(new, {}) is None
    monkeypatch.setattr(registry, "active", lambda: [*background, *chat])
    assert refuse(new, {}).status_code == 429
    assert refuse(new, {b"x-yunshu-class": b"background"}) is None


# ── the key store ───────────────────────────────────────────────────────


def test_key_class_is_stored_and_reaches_the_principal(tmp_path):
    store = KeyStore(tmp_path / "keys.json")
    rec, _ = store.create("mine")
    worker, secret = store.create("worker", request_class="background")
    assert store.public(rec)["class"] == "interactive"
    again = KeyStore(tmp_path / "keys.json")
    assert again.public(again._keys[worker.id])["class"] == "background"
    assert again.authenticate(secret).background
    assert again.principal_by_id(worker.id).background
    assert not again.principal_by_id(rec.id).background
    assert again.update(worker.id, {"class": "interactive"}).request_class == (
        "interactive"
    )
    assert again.rotate(worker.id)[0].request_class == "interactive"
    for bad in ("low", None, 1):
        with pytest.raises(ValueError, match="class must be one of"):
            again.update(worker.id, {"class": bad})
    with pytest.raises(ValueError, match="class must be one of"):
        again.create("x", request_class="low")


def test_key_written_before_classes_is_interactive():
    rec = KeyRecord.from_dict({"id": "k", "hash": "h"})
    assert rec.request_class == "interactive"


# ── background clients ──────────────────────────────────────────────────


def _client(answers):
    sent = []

    def handler(request):
        sent.append(request)
        return answers.pop(0) if len(answers) > 1 else answers[0]

    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://t"
    ), sent


@pytest.fixture
def no_wait(monkeypatch):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(request_class.asyncio, "sleep", sleep)
    return slept


@pytest.mark.asyncio
async def test_background_post_waits_out_a_busy_server(no_wait):
    busy = httpx.Response(503, headers={"retry-after": "120"}, json={})
    slot = httpx.Response(
        429, headers={"retry-after": "1"}, text="max_concurrent_exceeded"
    )
    client, sent = _client([busy, slot, httpx.Response(200, json={"ok": 1})])
    assert (await post_background(client, "/x", {})).status_code == 200
    assert len(sent) == 3 and no_wait == [30.0, 1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(
            429, headers={"retry-after": "9"}, text="requests_per_day_exceeded"
        ),
        httpx.Response(503, text="Model 'm' failed to load"),
        httpx.Response(400, text="bad"),
    ],
)
async def test_background_post_returns_answers_that_waiting_cannot_change(
    no_wait, answer
):
    client, sent = _client([answer])
    assert await post_background(client, "/x", {}) is not None
    assert len(sent) == 1 and no_wait == []


@pytest.mark.asyncio
async def test_background_post_gives_up_when_told(no_wait):
    client, sent = _client([httpx.Response(503, headers={"retry-after": "1"})])
    left = [False, False, True]
    response = await post_background(client, "/x", {}, lambda: left.pop(0))
    assert response.status_code == 503 and len(sent) == 3


def test_batch_lines_and_evals_are_background():
    import inspect

    from yunshu_gateway import evals_runner
    from yunshu_gateway.routers.batches import BatchJobRunner

    headers = BatchJobRunner._headers({"api": "openai", "principal": None})
    assert headers["X-Yunshu-Class"] == "background"
    assert "**BACKGROUND" in inspect.getsource(evals_runner.process)
