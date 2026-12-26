"""A request does not outlive its reply (B-584). What ran in it keeps its context for a while: a cancelled timer of asyncio's loop
until it was due (60 s for the send timer), a job kept for the reply cache until the next request. The context holds the
request's lease scope, and that held the whole ASGI scope, a body with pictures of 20 MB included."""
# ruff: noqa: F811  (imported fixtures are used as test arguments)

from __future__ import annotations

import asyncio
import contextvars
import gc
import weakref

import pytest

from tests.support.cpu_models import qwen_vocab_gguf
from tests.support.still_alive import alive_ids, alive_text, soon_gone
from tests.unit.test_cpu_gateway_hybrid_e2e import (  # noqa: F401
    WARM,
    model_dir,
    small_prefill_atoms,
)
from yunshu_engine.serving.lease_scope import lease_scope_now
from yunshu_gateway.middleware.body import BODY_KEY
from yunshu_gateway.middleware.disconnect import SCOPE_KEY, DisconnectWatchMiddleware
from yunshu_gateway.middleware.model_lease import ModelLeaseMiddleware


class Scope(dict):
    """An ASGI scope a weak reference can watch."""


def _http(body: bytes) -> Scope:
    return Scope(type="http", method="POST", path="/", headers=[], **{BODY_KEY: body})


async def _serve(scope, app, *, leave=False):
    """One request through the two middlewares, as the gateway stacks them."""
    messages = [{"type": "http.request", "body": b"", "more_body": False}]

    async def receive():
        if messages:
            return messages.pop()
        if not leave:
            await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message):
        await asyncio.sleep(0)

    await ModelLeaseMiddleware(DisconnectWatchMiddleware(app))(scope, receive, send)


async def _holders(ref) -> list[str]:
    await asyncio.sleep(
        0
    )  # the step that has just ended still holds its last exception
    gc.collect()
    held = ref()
    return [] if held is None else [repr(r)[:200] for r in gc.get_referrers(held)]


def test_the_body_goes_with_the_reply_while_its_send_timer_is_still_listed(monkeypatch):
    monkeypatch.setenv("YUNSHU_STREAM_STALL_S", "60")

    async def run():
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})

        # asyncio drops a cancelled timer at the head of its list, so an earlier one has to stand there, as on a server
        asyncio.get_running_loop().call_later(30, int)
        scope = _http(b"x" * 1000)
        ref = weakref.ref(scope)
        await _serve(scope, app)
        del scope
        timers = asyncio.get_running_loop()._scheduled  # type: ignore[attr-defined]
        assert any(t.cancelled() for t in timers), "no cancelled timer: nothing tested"
        return await _holders(ref)

    assert asyncio.run(run()) == []


def test_a_job_kept_after_the_reply_keeps_no_body():
    kept: list = []

    async def run():
        async def app(scope, receive, send):
            kept.extend([lease_scope_now(), contextvars.copy_context()])

        scope = _http(b"x" * 1000)
        ref = weakref.ref(scope)
        await _serve(scope, app)
        del scope
        return await _holders(ref)

    assert asyncio.run(run()) == []
    assert kept[0].closed and kept[0].gone() is False


@pytest.mark.parametrize("leave", [False, True])
def test_whether_the_client_left_is_still_known_afterwards(leave):
    kept: list = []

    async def run():
        async def app(scope, receive, send):
            kept.append(lease_scope_now())
            await receive()
            if leave:
                await scope[SCOPE_KEY].wait()
            assert kept[0].gone() is leave

        await _serve(_http(b""), app, leave=leave)

    asyncio.run(run())
    assert kept[0].gone() is leave


# ── the whole gateway ──────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(qwen_vocab_gguf() is None, reason="no tokenizer to build from")
@pytest.mark.parametrize("store", [None, "off"])
@pytest.mark.parametrize("path", ["chat/completions", "messages", "responses"])
def test_nothing_of_a_finished_request_stays_in_the_server(
    model_dir, path, store, monkeypatch
):
    """Its text was kept in the engine for up to 256 requests by a coordinator nobody read (B-587)."""
    from tests.support.cpu_serve import serve
    from yunshu_engine import memory_admission

    # a busy test machine is short of memory and refuses requests, rightly: here it has room
    room = memory_admission.HostMemory(1 << 40, 1 << 40, 0)
    monkeypatch.setattr(memory_admission.HostAdmission, "host", lambda _: room)

    mark = "zq" + path[:3] + "body"
    headers = {} if store is None else {"X-Yunshu-Cache-Store": store}

    def body(text):
        if path == "responses":
            # with the header it need not say that it is not to be stored
            named = {} if store else {"store": False}
            tool = {"type": "function", "name": "f", "description": f"{mark} tool"}
            return {
                "model": "x",
                "max_output_tokens": 4,
                "input": text,
                "instructions": f"{mark} system",
                "tools": [tool],
                **named,
            }
        return {
            "model": "x",
            "max_tokens": 4,
            "messages": [{"role": "user", "content": text}],
        }

    with serve(model_dir, **WARM) as (client, engine):
        text = "word and more " * 20
        # numbers that no other prompt has in this order
        text += " ".join(str(7919 * k % 9973) for k in range(60))
        for k in range(3):
            reply = client.post(
                f"/v1/{path}", json=body(f"{mark} {k} {text}"), headers=headers
            )
            assert reply.status_code == 200, reply.text[:300]
        del reply
        numbers = engine._tokenizer.encode(text[-200:], add_special_tokens=False)[8:72]
        assert len(numbers) == 64
        if store is None:
            # an ordinary prompt leaves its ids in the prefix cache and its text in the token-prefix cache, and nowhere else
            assert alive_ids(numbers), "the search finds what is there"
            engine._text_prompt_cache.clear()
        assert soon_gone(lambda: alive_text(mark)) == []
        if store == "off":
            assert soon_gone(lambda: alive_ids(numbers)) == []


@pytest.mark.parametrize(
    ("name", "draft"),
    [
        ("Qwen3.5-0.8B-MLX-bf16", "mtp"),
        ("Qwen3.5-0.8B-MLX-bf16", "off"),
        ("tiny/qwen4_moe", "mtp"),
    ],
)
def test_nothing_of_an_opted_out_request_stays_in_the_engine_of_a_real_model(
    name, draft, monkeypatch
):
    """The packed Qwen3.5 layer and the Qwen4 one keep other things between steps than the generic one above."""
    import threading

    from tests.unit.test_background_pause_real_model import _checkpoint
    from yunshu_engine import memory_admission
    from yunshu_engine.engine import Engine

    model = _checkpoint(name)
    if model is None:
        pytest.skip(f"{name} is not installed")
    room = memory_admission.HostMemory(1 << 40, 1 << 40, 0)
    monkeypatch.setattr(memory_admission.HostAdmission, "host", lambda _: room)
    monkeypatch.setenv("YUNSHU_DRAFT", draft)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    mark = "zq" + "engine"  # not in one piece: the source of this test is in memory too
    text = "word and more " * 100
    text += " ".join(str(7919 * k % 9973) for k in range(60))

    async def ask(engine, k, keep):
        event = threading.Event()
        event.cache_store = keep  # type: ignore[attr-defined]
        stream = engine.generate_stream(
            messages=[{"role": "user", "content": f"{mark} {k} {text}"}],
            cancel_event=event,
            max_tokens=12,
            temperature=0.0,
        )
        assert [o async for o in stream]

    async def main():
        engine = Engine(str(model))
        await engine.start()
        try:
            numbers = engine._tokenizer.encode(text[-200:], add_special_tokens=False)
            numbers = numbers[8:72]
            for k in range(2):
                await ask(engine, k, False)
            await asyncio.sleep(0.2)
            assert soon_gone(lambda: alive_text(mark)) == []
            assert soon_gone(lambda: alive_ids(numbers)) == []
            await ask(engine, 2, True)
            assert alive_ids(numbers), "the search finds what is there"
        finally:
            await engine.stop()

    asyncio.run(main())


def test_what_a_request_gave_away_is_emptied_with_it_and_not_before():
    """A background response runs on after the request that started it: with a dict, and a scope, of its own."""
    from yunshu_engine.serving.lease_scope import clear_with_request, lease_scope

    first, second = {"instructions": "a"}, {"instructions": "b"}
    clear_with_request({"no": "request"})  # nothing to wait for
    with lease_scope() as outer:
        clear_with_request(first)
        with lease_scope():
            clear_with_request(second)
            assert first and second
        assert first and not second
    assert not first and not outer.held
    with lease_scope() as scope:
        pass
    assert scope.closed and not scope.held


def test_the_pdfs_of_a_background_response_outlive_its_request(monkeypatch):
    import base64

    from yunshu_engine.serving.lease_scope import lease_scope
    from yunshu_gateway.wire.parsers import responses_messages as rm

    read = []
    monkeypatch.setattr(
        rm, "_pdf_input_text", lambda name, raw: read.append(name) or "text of it"
    )
    data = "data:application/pdf;base64," + base64.b64encode(b"%PDF").decode()
    block = {"type": "input_file", "filename": "a.pdf", "file_data": data}

    async def main():
        with lease_scope():
            await rm.extract_input_files([block])

            async def runner():
                with lease_scope():
                    await rm.extract_input_files([block])
                    await asyncio.sleep(0.05)  # the request has ended by now
                    return rm.input_file_text(block)

            job = asyncio.create_task(runner())
            await asyncio.sleep(0)
        assert not rm._PARSED.get()
        return await job

    assert asyncio.run(main()) == "text of it"
    assert read == ["a.pdf"]
