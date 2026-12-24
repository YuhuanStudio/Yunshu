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
    current_request_info,
)
from yunshu_engine.serving.work_scheduler import PRESENCE, WorkClass, current_class
from yunshu_gateway import admission, request_class
from yunshu_gateway.request_class import RequestClassMiddleware, post_background
from yunshu_gateway.security.key_store import KeyStore
from yunshu_gateway.security.principal import Principal
from yunshu_gateway.x_yunshu import RequestInfo, YunshuExtensionsMiddleware, registry

CHAT = "/v1/chat/completions"
IMAGE = "/v1/images/generations"


def call(path, *, key_background=False, header=None, hint=None, during=None):
    """Run one request through the class layer; what the app saw, and the messages sent."""
    seen, sent = {}, []
    info = RequestInfo("r", "POST", path)

    async def app(scope, receive, send):
        seen["priority"] = info.work.priority
        seen["reason"] = info.work.reason
        seen["subagent"] = info.subagent
        seen["detached"] = current_class.get().priority
        seen["present"] = PRESENCE.interactive_present()
        seen["generation"] = (
            RequestTracker().register("g", "m").cancel_event.work.priority
        )

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [
            *([(b"x-yunshu-class", header.encode())] if header else []),
            *([(b"x-claude-code-request-class", hint.encode())] if hint else []),
        ],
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


@pytest.mark.parametrize(
    "hint,header,key_background,subagent,priority",
    [
        ("subagent", None, False, True, 0),
        (" Subagent", None, False, True, 0),
        ("main", None, False, False, 0),
        ("teammate", None, False, False, 0),
        (None, None, False, False, 0),
        ("main", None, True, False, -1),  # a hint never raises
        ("subagent", "interactive", False, False, 0),  # the user's own word goes first
        ("subagent", "background", False, False, -1),
    ],
)
def test_claude_codes_hint_is_about_the_order_only(
    hint, header, key_background, subagent, priority
):
    seen, _ = call(CHAT, key_background=key_background, header=header, hint=hint)
    assert (seen["subagent"], seen["priority"]) == (subagent, priority)
    assert seen["present"] == (priority == 0)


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
    token = current_class.set(WorkClass(-1))
    try:
        gen = RequestTracker().register("g", "m")
    finally:
        current_class.reset(token)
    assert gen.cancel_event.work.background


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
        with info.work.served():
            await admission.lower_title_request({"messages": []})
            assert not info.work.background and slept == []
            await admission.lower_title_request(title)
            assert info.work.background
            assert info.work.reason == "opencode_title"
            assert slept == [0.5]
            assert not PRESENCE.interactive_present()
    finally:
        current_request_info.reset(token)


def test_queue_limit_holds_for_each_class_on_its_own(monkeypatch):
    """Background work must not take an interactive request's place, nor pile up without bound."""
    monkeypatch.setenv("YUNSHU_QUEUE_LIMIT", "2")
    background = [
        RequestInfo(str(i), "POST", CHAT, work=WorkClass(-1)) for i in range(5)
    ]
    chat = [RequestInfo(f"c{i}", "POST", CHAT) for i in range(2)]
    refuse = YunshuExtensionsMiddleware._refuse
    new = RequestInfo("n", "POST", CHAT)
    header = {b"x-yunshu-class": b"background"}
    monkeypatch.setattr(registry, "active", lambda: [*background, chat[0]])
    assert refuse(new, {}) is None
    full = refuse(new, header)
    assert full.status_code == 429 and b"queue_full" in full.body
    monkeypatch.setattr(registry, "active", lambda: [background[0], *chat])
    assert refuse(new, {}).status_code == 429
    assert refuse(new, header) is None


def test_background_request_waits_out_memory_pressure(monkeypatch):
    class Full:
        def pressure_refusal(self, in_flight):
            return 0.99

    monkeypatch.setattr(admission, "get_ledger", Full)
    assert admission.admit(1).status == 503
    assert admission.admit(1, background=True) is None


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
    full = httpx.Response(429, headers={"retry-after": "2"}, text="queue_full")
    client, sent = _client([busy, slot, full, httpx.Response(200, json={"ok": 1})])
    assert (await post_background(client, "/x", {})).status_code == 200
    assert len(sent) == 4 and no_wait == [60.0, 1.0, 2.0]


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


def test_batch_lines_and_evals_are_background(monkeypatch):
    from unittest.mock import MagicMock

    from yunshu_gateway import evals_runner
    from yunshu_gateway.routers.batches import BatchJobRunner

    headers = BatchJobRunner._headers({"api": "openai", "principal": None})
    assert headers["X-Yunshu-Class"] == "background"

    sent = []

    async def sample(client, *_args):
        sent.append(client.headers["X-Yunshu-Class"])
        raise ValueError("stop here")

    monkeypatch.setattr(evals_runner, "sample_from_model", sample)
    monkeypatch.setattr(evals_runner, "record_item", lambda *_args: None)
    store = MagicMock()
    store.get.return_value = {
        "eval_id": "eval_1",
        "_rows": [{"item": {}}],
        "_criteria": [],
        "data_source": {"type": "completions", "model": "m"},
    }
    asyncio.run(evals_runner.process(store, "run_1", MagicMock(), {}))
    assert sent == ["background"]


@pytest.mark.parametrize("priority,counted", [(0, True), (-1, False)])
def test_video_job_counts_as_interactive_only_when_it_is(
    monkeypatch, priority, counted
):
    from types import SimpleNamespace

    from yunshu_engine.serving.one_at_a_time import OneAtATime
    from yunshu_gateway.routers import videos

    seen = []

    class Engine:
        async def generate_video(self, *a, **k):
            seen.append(PRESENCE.interactive_present())
            raise ValueError("stop here")

    async def main():
        store = SimpleNamespace(lock=OneAtATime(), root=lambda: "/nowhere")
        cancel = RequestTracker().register("v", "m").cancel_event
        job = videos.VideoJob(
            id="v", model="m", prompt="p", seconds=1, size="8x8", seed=1, steps=1,
            turbo=False, cancel_event=cancel,
        )  # fmt: skip
        await videos._run(job, Engine(), store, 8, 8)

    token = current_class.set(WorkClass(priority))
    try:
        asyncio.run(main())
    finally:
        current_class.reset(token)
    assert seen == [counted]
    assert not PRESENCE.interactive_present()


# ── replies nobody has seen yet ─────────────────────────────────────────


def _engine_that_yields(times):
    """GenerateMixin over scripted runs: the first ``times`` give their memory up after one token."""
    from yunshu_engine.engine_generate import GenerateMixin
    from yunshu_engine.memory_admission import BackgroundYieldedError, refusal_text
    from yunshu_engine.request import RequestOutput

    class Engine(GenerateMixin):
        model_name = "m"
        _num_requests_processed = 0
        _total_reasoning_tokens = 0
        runs = 0

        async def _generate_stream_impl(self, messages, cancel_event, **kw):
            self.runs += 1
            yield RequestOutput(
                request_id="r", new_text=f"run{self.runs} ", completion_tokens=1
            )
            if self.runs <= times:
                yield RequestOutput(
                    request_id="r",
                    finished=True,
                    finish_reason="error",
                    error=refusal_text(BackgroundYieldedError("needed", 30)),
                )
                return
            yield RequestOutput(
                request_id="r",
                new_text="end",
                finished=True,
                finish_reason="stop",
                completion_tokens=2,
            )

    return Engine()


@pytest.mark.parametrize("grace", ["0", "120"])
def test_a_whole_background_reply_starts_again_unseen(monkeypatch, grace):
    """The client, and the token account that reads the same stream, see one reply."""
    import threading

    monkeypatch.setenv("YUNSHU_ORPHAN_GRACE_SECONDS", grace)
    engine = _engine_that_yields(2)
    event = threading.Event()
    event.work, event.whole_reply = WorkClass(-1), True

    async def main():
        return [o async for o in engine.generate_stream(prompt="x", cancel_event=event)]

    outs = asyncio.run(main())
    assert "".join(o.new_text for o in outs) == "run3 end"
    assert [o.completion_tokens for o in outs] == [1, 2]
    assert engine.runs == 3 and engine._num_requests_processed == 1


def test_a_streamed_background_reply_ends_with_the_retryable_error():
    import threading

    from yunshu_engine.memory_admission import MemoryBusyError, memory_limit_error

    engine = _engine_that_yields(1)
    event = threading.Event()
    event.work, event.whole_reply = WorkClass(-1), False

    async def main():
        return [o async for o in engine.generate_stream(prompt="x", cancel_event=event)]

    outs = asyncio.run(main())
    error = memory_limit_error(outs[-1].error)
    assert isinstance(error, MemoryBusyError) and error.retry_after_s == 30
    assert engine.runs == 1


def test_an_interactive_retry_does_not_adopt_a_background_generation(monkeypatch):
    """The adopted row would pause for as long as its adopter waits (review H26 B)."""
    import threading

    monkeypatch.setenv("YUNSHU_ORPHAN_GRACE_SECONDS", "120")
    engine = _engine_that_yields(0)
    chat, background = threading.Event(), threading.Event()
    background.work = WorkClass(-1)
    params = {"temperature": 0.0}
    assert engine._orphan_key([], params, chat) == engine._orphan_key([], params, None)
    assert engine._orphan_key([], params, chat) != engine._orphan_key(
        [], params, background
    )


# ── batches: the end of a batch reaches a paused line ───────────────────


@pytest.mark.parametrize("end", ["cancelling", "expired", "deleted"])
def test_a_paused_batch_line_ends_with_its_batch(monkeypatch, end):
    from yunshu_gateway.routers import batches

    monkeypatch.setattr(batches, "WATCH_SECONDS", 0.02)
    monkeypatch.setattr(batches, "CANCEL_GRACE_SECONDS", 1.0)
    cancelled, sent = [], []
    monkeypatch.setattr(batches, "cancel_by_id", lambda rid: cancelled.append(rid))
    rec = {"id": "b", "status": "in_progress", "expires_at": 1e12}
    stored = {"b": rec}

    class Client:
        async def post(self, url, json, headers):
            sent.append(headers["X-Request-Id"])
            while (
                not cancelled
            ):  # paused: it ends only when its generation is cancelled
                await asyncio.sleep(0.01)
            return httpx.Response(200, json={})

    class Store:
        def load_batch(self, bid):
            return stored.get(bid)

    async def main():
        runner = batches.BatchJobRunner()
        task = asyncio.create_task(runner._post(Store(), rec, Client(), "/x", {}))
        await asyncio.sleep(0.1)
        assert not task.done()
        if end == "cancelling":
            rec["status"] = "cancelling"
        elif end == "expired":
            rec["expires_at"] = 0
        else:
            stored.clear()
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is None
    assert cancelled == sent and len(sent) == 1


def test_a_batch_line_that_finishes_is_returned(monkeypatch):
    from yunshu_gateway.routers import batches

    class Client:
        async def post(self, url, json, headers):
            return httpx.Response(200, json={"ok": 1})

    response = asyncio.run(
        batches.BatchJobRunner()._post(None, {}, Client(), "/x", {})  # type: ignore[arg-type]
    )
    assert response.json() == {"ok": 1}
