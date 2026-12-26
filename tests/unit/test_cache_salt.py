"""The ``cache_salt`` request field (B-281, review H89): a request under another salt restores nothing, and every
request the server builds for the engine on a client's behalf keeps the salt."""

import pathlib
import re
import threading
import time
import types

import pytest

from tests.support.wire_harness import Script, install

mx = pytest.importorskip("mlx.core")

from tests.support.apc_write_behind_support import _cache, _disk_mgr, _ids  # noqa: E402
from yunshu_engine.batch_runner import BatchRunner  # noqa: E402
from yunshu_engine.engine import Engine  # noqa: E402
from yunshu_gateway.server_tools import chat_bridge  # noqa: E402
from yunshu_gateway.wire.parsers import anthropic, completions, openai_chat, responses  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2] / "python"
MSG = [{"role": "user", "content": "hi"}]
APIS = {
    "/v1/chat/completions": {"model": "m", "messages": MSG},
    "/v1/completions": {"model": "m", "prompt": "hi"},
    "/v1/responses": {"model": "m", "input": "hi", "store": False},
    "/v1/messages": {"model": "m", "messages": MSG, "max_tokens": 8},
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", APIS)
def test_every_api_hands_the_salt_to_the_engine(monkeypatch, path, stream):
    client, engine = install(monkeypatch, Script(pieces=["ok"]))
    r = client.post(
        path, json={**APIS[path], "stream": stream, "cache_salt": "tenant-a"}
    )
    assert r.status_code == 200, r.text
    assert [c.get("cache_salt") for c in engine.calls] == ["tenant-a"]


def test_a_background_response_keeps_the_salt(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["ok"]))
    body = {"model": "m", "input": "hi", "background": True, "cache_salt": "tenant-a"}
    with client:
        r = client.post("/v1/responses", json=body)
        assert r.status_code == 200, r.text
        end = time.monotonic() + 10
        while not engine.calls and time.monotonic() < end:
            time.sleep(0.02)
    assert [c.get("cache_salt") for c in engine.calls] == ["tenant-a"]


def test_every_generation_request_has_the_field():
    for model in (
        openai_chat.ChatCompletionRequest,
        completions.CompletionRequest,
        responses.ResponsesRequest,
        anthropic.AnthropicMessagesRequest,
    ):
        assert "cache_salt" in model.model_fields, model.__name__


def test_responses_compaction_stays_under_the_salt(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["Summary."]))
    said = [
        {"type": "message", "role": "user", "content": "the code is 41"},
        {"type": "message", "role": "assistant", "content": "noted"},
        {"type": "compaction_trigger"},
    ]
    body = {"model": "m", "input": said, "store": False, "cache_salt": "tenant-a"}
    assert client.post("/v1/responses", json=body).status_code == 200
    assert engine.calls and {c.get("cache_salt") for c in engine.calls} == {"tenant-a"}


def test_the_compact_endpoint_stays_under_the_salt(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["Summary."]))
    said = [
        {"type": "message", "role": "user", "content": "the code is 41"},
        {"type": "message", "role": "assistant", "content": "noted"},
    ]
    r = client.post(
        "/v1/responses/compact",
        json={"model": "m", "input": said, "cache_salt": "tenant-a"},
    )
    assert r.status_code == 200, r.text
    assert engine.calls and {c.get("cache_salt") for c in engine.calls} == {"tenant-a"}


def test_messages_compaction_stays_under_the_salt(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["Summary."]))
    said = [
        {"role": "user", "content": "OLD " + "word " * 60000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "LAST"},
    ]
    edit = {
        "type": "compact_20260112",
        "trigger": {"type": "input_tokens", "value": 50000},
    }
    r = client.post(
        "/v1/messages",
        json={
            "model": "m",
            "max_tokens": 8,
            "messages": said,
            "context_management": {"edits": [edit]},
            "cache_salt": "tenant-a",
        },
    )
    assert r.status_code == 200, r.text
    assert len(engine.calls) >= 2  # the summary and the reply
    assert {c.get("cache_salt") for c in engine.calls} == {"tenant-a"}


def test_the_server_tool_bridge_keeps_the_salt():
    names = re.findall(r'"([a-z_]+)",', pathlib.Path(chat_bridge.__file__).read_text())
    assert "cache_salt" in names


# every place that asks the engine for tokens, and how the client's salt gets there
CALLERS = {
    "yunshu_gateway/routers/chat.py": "request field",
    "yunshu_gateway/routers/completions.py": "request field",
    "yunshu_gateway/routers/responses.py": "request field",
    "yunshu_gateway/routers/anthropic.py": "request field",
    "yunshu_gateway/responses_context.py": "compaction: passed to summarize",
    "yunshu_gateway/routers/mcp.py": "no salt field in this protocol",
    "yunshu_gateway/realtime/session.py": "no salt field in this protocol",
    "yunshu_gateway/routers/tavily.py": "the server's own research prompts",
    "yunshu_gateway/routers/yunshu/model_ops.py": "the server's own probe prompts",
    "yunshu_engine/engine_generate.py": "request kwargs through _runner_kwargs",
    "yunshu_engine/engine.py": "rehearsal takes the request's salt; load and warm-up have none",
}


def test_a_new_caller_of_the_engine_says_how_it_carries_the_salt():
    asks = re.compile(
        r'to_engine_kwargs\(|_runner_kwargs\(|post\(\s*"/v1/chat/completions"'
    )
    found = {
        str(p.relative_to(ROOT))
        for top in ("yunshu_gateway", "yunshu_engine")
        for p in (ROOT / top).rglob("*.py")
        if p.name != "request.py" and asks.search(p.read_text())
    }
    assert found == set(CALLERS)


async def test_the_next_turn_rehearsal_is_under_the_request_salt(monkeypatch):
    from yunshu_engine import next_turn, settings
    from yunshu_engine.kernels import preempt

    real = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda n: "exact" if n == "YUNSHU_NEXT_TURN_PREFILL" else real(n),
    )
    monkeypatch.setattr(preempt, "supported", lambda: True)
    monkeypatch.setattr(next_turn, "ineligible_reason", lambda **kw: None)
    got = []

    async def rehearse(*args):
        got.append(args[-1])

    engine = types.SimpleNamespace(
        _active_count=1,
        _batch_runner=object(),
        _cancel_rehearsal=lambda: None,
        _rehearse=rehearse,
    )
    Engine._maybe_rehearse(
        engine,
        MSG,
        "a reply",
        finish_reason="stop",
        completion_tokens=50,
        enable_thinking=None,
        tpl_extra=None,
        has_media=False,
        kwargs={"cache_salt": "tenant-a", "temperature": 1.0},
    )
    await engine._rehearsal_task
    assert got == [{"cache_salt": "tenant-a"}]


def _salt(value):
    job = types.SimpleNamespace(
        salt=None, prompt_kwargs=None, adapter=None, cache_salt=value, cache_plan=None
    )
    return BatchRunner._driver_extra_hash(
        types.SimpleNamespace(apc_semantic_hash=0), job
    )


def _lookup(mgr, ids, value):
    mgr.begin_request()
    return mgr.lookup_exact_cache(ids + [7, 7], extra_hash=_salt(value))[1]


@pytest.mark.parametrize("tier", ["ram", "queued", "ssd"])
def test_another_salt_restores_nothing_from_any_tier(tmp_path, tier):
    ids = _ids(2000, 96)
    mgr = _disk_mgr(tmp_path, persist_on_store=tier != "ram")
    gate = threading.Event()
    if tier == "queued":
        real = mgr.disk._write_payload
        mgr.disk._write_payload = lambda *a: (gate.wait(10), real(*a))[1]
    mgr.begin_request()
    assert mgr.store_exact_cache(ids, _cache(96), extra_hash=_salt("a"))
    if tier == "queued":
        mgr._exact_cache.clear()  # only the write in flight holds it
    if tier == "ssd":
        mgr.disk.flush()
        mgr = _disk_mgr(tmp_path)  # a restart: the file is all there is
    assert _lookup(mgr, ids, "b") == 0
    assert _lookup(mgr, ids, None) == 0
    assert _lookup(mgr, ids, "a") == 96  # the path works: the same salt hits
    gate.set()
    mgr.close()


def test_a_reply_is_followed_only_under_its_own_salt():
    class Job:
        def __init__(self, ids, salt):
            self.ids, self.key_ids, self.generated = ids, None, [5]
            self.cache_salt, self.adapter = salt, None

    held = Job([1, 2], "a")
    runner = types.SimpleNamespace(_decode_pending=(None, held))
    assert BatchRunner._decode_follows(runner, Job([1, 2, 5, 9], "a"))
    assert not BatchRunner._decode_follows(runner, Job([1, 2, 5, 9], None))
    assert not BatchRunner._decode_follows(runner, Job([1, 2, 5, 9], "b"))


def test_the_salt_keeps_unsalted_keys():
    assert _salt(None) == 0
    assert len({_salt(None), _salt("a"), _salt("b")}) == 3
    assert _salt("a") == _salt("a")


@pytest.mark.parametrize("dialect", ["responses", "messages"])
def test_the_separate_summary_form_reads_and_writes_under_the_salt(
    monkeypatch, tmp_path, dialect
):
    """A request with server-side tools is summed up through chat completions, not as the conversation's turn: the
    summary's engine call carries the salt, and what it stores is found under that salt alone."""
    from yunshu_gateway import responses_context

    real, separate = responses_context.summarize, []

    async def spy(*args, **kw):
        separate.append(kw.get("cache_salt"))
        return await real(*args, **kw)

    monkeypatch.setattr(responses_context, "summarize", spy)
    client, engine = install(monkeypatch, Script(pieces=["Summary."]))
    if dialect == "responses":
        said = [
            {"type": "message", "role": "user", "content": "the code is 41"},
            {"type": "message", "role": "assistant", "content": "noted"},
            {"type": "compaction_trigger"},
        ]
        r = client.post(
            "/v1/responses",
            json={
                "model": "m",
                "input": said,
                "store": False,
                "tools": [{"type": "web_search"}],
                "cache_salt": "tenant-a",
            },
        )
    else:
        said = [
            {"role": "user", "content": "OLD " + "word " * 60000},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "LAST"},
        ]
        edit = {
            "type": "compact_20260112",
            "trigger": {"type": "input_tokens", "value": 50000},
            "pause_after_compaction": True,
        }
        r = client.post(
            "/v1/messages",
            json={
                "model": "m",
                "max_tokens": 8,
                "messages": said,
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
                "context_management": {"edits": [edit]},
                "cache_salt": "tenant-a",
            },
        )
    assert r.status_code == 200, r.text
    assert separate == ["tenant-a"]  # the separate form ran, once
    under = engine.calls[0].get("cache_salt")
    ids = _ids(3000, 96)
    mgr = _disk_mgr(tmp_path)
    mgr.begin_request()
    assert mgr.store_exact_cache(ids, _cache(96), extra_hash=_salt(under))
    assert _lookup(mgr, ids, "tenant-b") == 0
    assert _lookup(mgr, ids, None) == 0
    assert _lookup(mgr, ids, "tenant-a") == 96
    mgr.close()
