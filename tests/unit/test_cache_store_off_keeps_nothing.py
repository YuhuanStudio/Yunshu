"""``X-Yunshu-Cache-Store: off``: every store that outlives a request writes nothing of it and changes nothing of an earlier one."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from yunshu_engine.request_tracker import current_request_info, keeping, may_keep


@pytest.fixture
def off():
    token = current_request_info.set(SimpleNamespace(cache_store=False))
    yield
    current_request_info.reset(token)


def _event(store):
    ev = threading.Event()
    if store is not None:
        ev.cache_store = store
    return ev


def test_may_keep_follows_the_request_and_the_event_of_a_thread_without_its_context(
    off,
):
    assert not may_keep()
    with keeping(_event(None)):
        assert may_keep()
    assert not may_keep()
    seen = []

    def work():
        seen.append(may_keep())  # a pool thread has no request context
        with keeping(_event(False)):
            seen.append(may_keep())
        seen.append(may_keep())

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert seen == [True, False, True]


# store -> (write one entry for ``name``, what it holds now)
def _token_counts():
    from yunshu_engine.tokens import TokenCountCache

    c, tok = TokenCountCache(), SimpleNamespace(encode=lambda t: t.split())
    return lambda n: c.count(f"text of {n}", tok), lambda: dict(c._counts)


def _prompt_ids():
    from yunshu_engine.engine_prompt import _VLMTextPromptCache

    c = _VLMTextPromptCache(max_entries=1)
    return lambda n: c.put_token_ids(n, [1, 2]), lambda: list(c._cache)


def _templates():
    from yunshu_engine.engine_prompt import _VLMTextPromptCache

    c = _VLMTextPromptCache(max_entries=1)
    return lambda n: c.put_template_text(n, n), lambda: dict(c._template_cache)


def _token_prefixes():
    from yunshu_engine.tokenizer_prefix import TokenizerPrefixCache

    c = TokenizerPrefixCache(max_entries=1)
    return (
        lambda n: c._remember(f"{n}<|im_end|>", [1, 9], "<|im_end|>", 9, None),
        lambda: list(c.entries),
    )


def _features():
    from yunshu_engine.feature_cache import FeatureStore

    class Array:
        nbytes, dtype = 8, None

        def view(self, _):
            return self

    c = FeatureStore(8)
    return lambda n: c.put((n,), Array()), lambda: list(c._entries)


def _tool_calls():
    from yunshu_gateway import tool_echo

    tool_echo._calls.clear()
    return lambda n: tool_echo.remember(n, "Edit", "{}"), lambda: dict(tool_echo._calls)


def _tool_results():
    from yunshu_gateway.server_tools import replay_texts as r

    r.clear()
    return lambda n: r.put("me", n, r.Replay(n)), lambda: dict(r._entries)


def _pages():
    from yunshu_gateway.server_tools.research.cache import PageCache
    from yunshu_gateway.server_tools.webfetch import FetchResult

    c = PageCache()
    page = SimpleNamespace(
        **dict.fromkeys(FetchResult.__dataclass_fields__, ""),
    )
    page.redirects, page.metadata = (), {}
    return lambda n: c.put(f"http://x/{n}", page), lambda: list(c.rows)


STORES = [
    _token_counts,
    _prompt_ids,
    _templates,
    _token_prefixes,
    _features,
    _tool_calls,
    _tool_results,
    _pages,
]


@pytest.mark.parametrize("make", STORES, ids=lambda f: f.__name__.strip("_"))
def test_a_store_takes_an_ordinary_request_and_nothing_of_one_that_opted_out(make):
    write, held = make()
    write("first")
    before = held()
    assert len(before) == 1, "the store works"
    token = current_request_info.set(SimpleNamespace(cache_store=False))
    try:
        write("secret")
        write("first")  # not refreshed either
    finally:
        current_request_info.reset(token)
    assert held() == before
    write("third")
    assert held() != before


def test_the_reply_cache_serves_a_kept_reply_and_keeps_none():
    from yunshu_gateway.middleware.response_cache import ResponseCacheMiddleware
    from yunshu_gateway.response_cache import ResponseCache

    calls = []

    async def app(scope, receive, send):
        calls.append(1)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b'{"n": %d}' % len(calls)})

    cache = ResponseCache()
    cache._enabled = True  # YUNSHU_RESPONSE_CACHE
    state = SimpleNamespace(
        registry=SimpleNamespace(generation=lambda: 1), response_cache=cache
    )
    mw = ResponseCacheMiddleware(app)

    async def ask(text, store):
        body = json.dumps({"temperature": 0, "prompt": text}).encode()
        sent = []

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(m):
            sent.append(m)

        await mw(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/completions",
                "query_string": b"",
                "headers": [] if store else [(b"x-yunshu-cache-store", b"off")],
                "app": SimpleNamespace(state=state),
            },
            receive,
            send,
        )
        await asyncio.gather(*list(mw._pending_cache_tasks))
        return json.loads(b"".join(m.get("body", b"") for m in sent))["n"]

    async def main():
        assert [await ask("a", False), await ask("a", False)] == [1, 2], "kept nothing"
        assert [await ask("a", True), await ask("a", True)] == [3, 3], "the cache works"
        assert await ask("a", False) == 3, "reading is allowed"

    asyncio.run(main())


@pytest.mark.parametrize("store", [True, False])
def test_a_reply_whose_client_left_is_parked_only_for_a_request_that_may_be_kept(store):
    pytest.importorskip("mlx.core")
    from yunshu_engine import orphan_adoption
    from yunshu_engine.engine_generate import GenerateMixin

    seen = []

    async def run(key, *_, **__):
        seen.append(key)
        return
        yield

    async def main(monkeypatch):
        monkeypatch.setattr(orphan_adoption, "run", run)
        eng = SimpleNamespace(
            model_name="m", _num_requests_processed=0, _total_reasoning_tokens=0
        )
        async for _ in GenerateMixin._adoptable_stream(eng, [], _event(store), "k", {}):
            pass

    with pytest.MonkeyPatch.context() as mp:
        asyncio.run(main(mp))
    assert seen == ["k" if store else None]
