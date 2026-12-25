"""OpenAI Batch API and Anthropic Message Batches with a fake loopback target."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway import files_store
from yunshu_gateway.routers import batches as batches_router
from yunshu_gateway.routers import files as files_router

ANTH = {"anthropic-version": "2023-06-01"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    files_store.reset_store()
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(
            {"path": request.url.path, "body": body, "headers": dict(request.headers)}
        )
        if body.get("model") == "boom":
            return httpx.Response(
                400,
                json={
                    "error": {"message": "bad model", "type": "invalid_request_error"}
                },
            )
        if request.url.path == "/v1/messages":
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                },
            )
        return httpx.Response(
            200,
            headers={"x-request-id": "rid-1"},
            json={"id": "chatcmpl-1", "choices": [{"message": {"content": "ok"}}]},
        )

    runner = batches_router.runner
    runner.autostart = False
    runner.yield_seconds = 0
    state = {"handler": handler}
    runner.client_factory = lambda base, headers: httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: state["handler"](r)),
        base_url=base,
        headers=headers,
    )
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(files_router.router, prefix="/v1")
    app.include_router(batches_router.router, prefix="/v1")
    client = TestClient(app)
    yield client, calls, state
    runner.autostart = True
    runner.client_factory = batches_router._default_client
    runner.yield_seconds = 0.05
    files_store.reset_store()


def drain():
    asyncio.run(batches_router.runner.process_all())


def jsonl(*rows) -> bytes:
    return b"\n".join(json.dumps(r).encode() for r in rows) + b"\n"


def chat_line(cid, model="m", url="/v1/chat/completions"):
    return {
        "custom_id": cid,
        "method": "POST",
        "url": url,
        "body": {"model": model, "messages": [{"role": "user", "content": "hi"}]},
    }


def upload_batch_file(client, data: bytes, purpose="batch") -> str:
    r = client.post(
        "/v1/files",
        data={"purpose": purpose},
        files={"file": ("in.jsonl", data, "application/x-jsonl")},
    )
    return r.json()["id"]


def create(client, fid, endpoint="/v1/chat/completions", **extra):
    return client.post(
        "/v1/batches",
        json={
            "input_file_id": fid,
            "endpoint": endpoint,
            "completion_window": "24h",
            **extra,
        },
    )


def test_openai_sdk_batch_flow(env):
    client, calls, _ = env
    openai = pytest.importorskip("openai")
    sdk = openai.OpenAI(
        base_url="http://testserver/v1", api_key="x", http_client=client
    )
    f = sdk.files.create(
        file=(
            "in.jsonl",
            jsonl(chat_line("a"), chat_line("b", "boom"), chat_line("c")),
            "application/x-jsonl",
        ),
        purpose="batch",
    )
    b = sdk.batches.create(
        input_file_id=f.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"k": "v"},
    )
    assert (
        b.id.startswith("batch_")
        and b.status == "validating"
        and b.request_counts.total == 3
    )
    assert b.metadata == {"k": "v"} and b.expires_at == b.created_at + 86400
    drain()
    b = sdk.batches.retrieve(b.id)
    assert b.status == "completed" and b.completed_at and b.in_progress_at
    assert (b.request_counts.completed, b.request_counts.failed) == (2, 1)
    out = [json.loads(x) for x in sdk.files.content(b.output_file_id).text.splitlines()]
    assert [o["custom_id"] for o in out] == ["a", "c"]
    assert out[0]["id"].startswith("batch_req_") and out[0]["error"] is None
    assert (
        out[0]["response"]["status_code"] == 200
        and out[0]["response"]["request_id"] == "rid-1"
    )
    assert out[0]["response"]["body"]["id"] == "chatcmpl-1"
    err = [json.loads(x) for x in sdk.files.content(b.error_file_id).text.splitlines()]
    assert err[0]["custom_id"] == "b" and err[0]["response"]["status_code"] == 400
    assert [x.id for x in sdk.batches.list()] == [b.id]
    assert calls[0]["body"]["stream"] is False and len(calls) == 3


def test_openai_bad_requests(env):
    client, _, _ = env
    fid = upload_batch_file(client, jsonl(chat_line("a")))
    assert create(client, fid, "/v1/nope").status_code == 400
    assert (
        client.post(
            "/v1/batches",
            json={
                "input_file_id": fid,
                "endpoint": "/v1/chat/completions",
                "completion_window": "1h",
            },
        ).status_code
        == 400
    )
    assert create(client, "file_" + "0" * 24).status_code == 400
    other = upload_batch_file(client, jsonl(chat_line("a")), purpose="assistants")
    assert create(client, other).status_code == 400
    assert client.post("/v1/batches", content=b"nope").status_code == 400
    assert create(client, fid, metadata={"a": 1}).status_code == 400
    assert client.get("/v1/batches/batch_" + "0" * 24).status_code == 404
    assert client.get("/v1/batches/../x").status_code in (404, 405)


@pytest.mark.parametrize(
    "payload,code",
    [
        (
            b'{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", "body": {}}\nnot json\n',
            "invalid_json_line",
        ),
        (
            jsonl({"method": "POST", "url": "/v1/chat/completions", "body": {}}),
            "missing_custom_id",
        ),
        (jsonl(chat_line("a"), chat_line("a")), "duplicate_custom_id"),
        (jsonl(chat_line("a", url="/v1/embeddings")), "invalid_url"),
        (b"\n\n", "empty_file"),
    ],
)
def test_bad_jsonl_fails_batch(env, payload, code):
    client, _, _ = env
    b = create(client, upload_batch_file(client, payload)).json()
    assert b["status"] == "failed" and b["failed_at"]
    assert code in [e["code"] for e in b["errors"]["data"]]
    drain()  # nothing to run
    assert client.get(f"/v1/batches/{b['id']}").json()["status"] == "failed"


def test_line_limit(env, monkeypatch):
    client, _, _ = env
    monkeypatch.setattr(batches_router, "MAX_OPENAI_LINES", 3)
    data = jsonl(*[chat_line(f"c{i}") for i in range(5)])
    b = create(client, upload_batch_file(client, data)).json()
    assert b["status"] == "failed"
    assert b["errors"]["data"][0]["code"] == "batch_request_limit_exceeded"


def test_cancel_before_start_and_mid_batch(env):
    client, calls, state = env
    b = create(
        client, upload_batch_file(client, jsonl(chat_line("a"), chat_line("b")))
    ).json()
    c = client.post(f"/v1/batches/{b['id']}/cancel").json()
    assert c["status"] == "cancelling" and c["cancelling_at"]
    drain()
    got = client.get(f"/v1/batches/{b['id']}").json()
    assert got["status"] == "cancelled" and got["cancelled_at"] and not calls
    assert client.post(f"/v1/batches/{b['id']}/cancel").status_code == 409

    b2 = create(
        client,
        upload_batch_file(client, jsonl(*[chat_line(f"r{i}") for i in range(4)])),
    ).json()
    inner = state["handler"]

    def cancelling(request):
        resp = inner(request)
        if len([c for c in calls if c["body"]]) == 2:
            client.post(f"/v1/batches/{b2['id']}/cancel")
        return resp

    state["handler"] = cancelling
    drain()
    got = client.get(f"/v1/batches/{b2['id']}").json()
    assert got["status"] == "cancelled" and got["request_counts"] == {
        "total": 4,
        "completed": 2,
        "failed": 0,
    }
    out = client.get(f"/v1/files/{got['output_file_id']}/content").text.splitlines()
    assert len(out) == 2


def test_resume_after_restart(env):
    client, calls, state = env
    b = create(
        client,
        upload_batch_file(client, jsonl(*[chat_line(f"r{i}") for i in range(4)])),
    ).json()
    inner = state["handler"]

    class Crash(BaseException):
        pass

    def crashing(request):
        if len(calls) >= 2:
            raise Crash
        return inner(request)

    state["handler"] = crashing
    with pytest.raises(Crash):
        drain()
    rec = files_store.get_store().load_batch(b["id"])
    assert rec["status"] == "in_progress" and rec["counts"]["succeeded"] == 2
    files_store.reset_store()  # simulate a fresh process
    state["handler"] = inner
    calls.clear()
    drain()
    got = client.get(f"/v1/batches/{b['id']}").json()
    assert got["status"] == "completed" and got["request_counts"]["completed"] == 4
    assert [c["body"]["messages"][0]["content"] for c in calls] == [
        "hi",
        "hi",
    ]  # only 2 remaining ran
    out = [
        json.loads(x)["custom_id"]
        for x in client.get(
            f"/v1/files/{got['output_file_id']}/content"
        ).text.splitlines()
    ]
    assert out == ["r0", "r1", "r2", "r3"]


def test_openai_list_pagination(env):
    client, _, _ = env
    fid = upload_batch_file(client, jsonl(chat_line("a")))
    ids = [create(client, fid).json()["id"] for _ in range(3)]
    p1 = client.get("/v1/batches?limit=2").json()
    assert p1["has_more"] is True and len(p1["data"]) == 2
    p2 = client.get(f"/v1/batches?limit=2&after={p1['last_id']}").json()
    assert len(p2["data"]) == 1 and p2["has_more"] is False
    assert sorted([x["id"] for x in p1["data"] + p2["data"]]) == sorted(ids)
    assert client.get("/v1/batches?limit=101").status_code == 400


def test_expiry(env):
    client, calls, _ = env
    b = create(client, upload_batch_file(client, jsonl(chat_line("a")))).json()
    store = files_store.get_store()
    rec = store.load_batch(b["id"])
    rec["expires_at"] = int(time.time()) - 1
    store.save_batch(rec)
    drain()
    got = client.get(f"/v1/batches/{b['id']}").json()
    assert got["status"] == "expired" and got["expired_at"] and not calls


def test_end_to_end_with_worker_task(env):
    client, _, _ = env
    batches_router.runner.autostart = True
    with TestClient(client.app) as c:
        b = c.post(
            "/v1/messages/batches",
            headers=ANTH,
            json={
                "requests": [
                    {
                        "custom_id": "x1",
                        "params": {
                            "model": "m",
                            "max_tokens": 5,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    }
                ]
            },
        ).json()
        for _ in range(100):
            got = c.get(f"/v1/messages/batches/{b['id']}", headers=ANTH).json()
            if got["processing_status"] == "ended":
                break
            time.sleep(0.05)
        assert (
            got["processing_status"] == "ended"
            and got["request_counts"]["succeeded"] == 1
        )
        asyncio.run(batches_router.stop_runner())


# -- Anthropic ------------------------------------------------------------


def areq(cid, model="m"):
    return {
        "custom_id": cid,
        "params": {
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        },
    }


def test_anthropic_batch_flow(env):
    client, calls, _ = env
    r = client.post(
        "/v1/messages/batches",
        headers=ANTH,
        json={"requests": [areq("ok-1"), areq("bad_2", "boom")]},
    )
    assert r.status_code == 200
    b = r.json()
    assert b["id"].startswith("msgbatch_") and b["type"] == "message_batch"
    assert b["processing_status"] == "in_progress" and b["results_url"] is None
    assert b["request_counts"] == {
        "processing": 2,
        "succeeded": 0,
        "errored": 0,
        "canceled": 0,
        "expired": 0,
    }
    assert (
        client.get(f"/v1/messages/batches/{b['id']}/results", headers=ANTH).status_code
        == 409
    )
    drain()
    got = client.get(f"/v1/messages/batches/{b['id']}", headers=ANTH).json()
    assert got["processing_status"] == "ended" and got["ended_at"]
    assert got["request_counts"] == {
        "processing": 0,
        "succeeded": 1,
        "errored": 1,
        "canceled": 0,
        "expired": 0,
    }
    assert (
        got["results_url"] == f"http://testserver/v1/messages/batches/{b['id']}/results"
    )
    res = client.get(got["results_url"], headers=ANTH)
    assert res.headers["content-type"].startswith("application/x-jsonl")
    rows = {j["custom_id"]: j["result"] for j in map(json.loads, res.text.splitlines())}
    assert (
        rows["ok-1"]["type"] == "succeeded"
        and rows["ok-1"]["message"]["role"] == "assistant"
    )
    assert rows["bad_2"]["type"] == "errored"
    assert (
        rows["bad_2"]["error"]["type"] == "error"
        and rows["bad_2"]["error"]["error"]["message"] == "bad model"
    )
    assert (
        calls[0]["headers"]["anthropic-version"] == "2023-06-01"
        and calls[0]["path"] == "/v1/messages"
    )
    lst = client.get("/v1/messages/batches", headers=ANTH).json()
    assert lst["first_id"] == b["id"] and lst["has_more"] is False
    assert client.delete(f"/v1/messages/batches/{b['id']}", headers=ANTH).json() == {
        "id": b["id"],
        "type": "message_batch_deleted",
    }
    assert (
        client.get(f"/v1/messages/batches/{b['id']}", headers=ANTH).status_code == 404
    )


def test_anthropic_validation_and_envelope(env):
    client, _, _ = env
    for payload in (
        {},
        {"requests": []},
        {"requests": [{"custom_id": "bad id!", "params": {}}]},
        {"requests": [areq("a"), areq("a")]},
        {"requests": [{"custom_id": "a", "params": {"model": "m"}}]},
    ):
        r = client.post(
            "/v1/messages/batches", json=payload
        )  # no anthropic-version header
        assert r.status_code == 400
        assert (
            r.json()["type"] == "error"
            and r.json()["error"]["type"] == "invalid_request_error"
        )
    assert (
        client.get("/v1/messages/batches/msgbatch_" + "0" * 24).json()["error"]["type"]
        == "not_found_error"
    )
    assert client.get("/v1/messages/batches?limit=0").status_code == 400


def test_anthropic_cancel_and_delete_rules(env):
    client, calls, _ = env
    b = client.post(
        "/v1/messages/batches", json={"requests": [areq("a"), areq("b")]}
    ).json()
    assert client.delete(f"/v1/messages/batches/{b['id']}").status_code == 400
    c = client.post(f"/v1/messages/batches/{b['id']}/cancel").json()
    assert c["processing_status"] == "canceling" and c["cancel_initiated_at"]
    drain()
    got = client.get(f"/v1/messages/batches/{b['id']}").json()
    assert got["processing_status"] == "ended"
    assert (
        got["request_counts"]["canceled"] == 2
        and got["request_counts"]["processing"] == 0
    )
    rows = [
        json.loads(x)
        for x in client.get(f"/v1/messages/batches/{b['id']}/results").text.splitlines()
    ]
    assert {r["result"]["type"] for r in rows} == {"canceled"} and not calls
    assert client.post(f"/v1/messages/batches/{b['id']}/cancel").status_code == 400


def test_anthropic_list_pagination(env):
    client, _, _ = env
    ids = [
        client.post("/v1/messages/batches", json={"requests": [areq("a")]}).json()["id"]
        for _ in range(3)
    ]
    p1 = client.get("/v1/messages/batches?limit=2").json()
    assert len(p1["data"]) == 2 and p1["has_more"] is True
    p2 = client.get(f"/v1/messages/batches?limit=2&after_id={p1['last_id']}").json()
    assert len(p2["data"]) == 1 and p2["has_more"] is False
    back = client.get(f"/v1/messages/batches?before_id={p2['data'][0]['id']}").json()
    assert [x["id"] for x in back["data"]] == [x["id"] for x in p1["data"]]
    assert sorted(x["id"] for x in p1["data"] + p2["data"]) == sorted(ids)


def test_openai_and_anthropic_batches_are_separate(env):
    client, _, _ = env
    client.post("/v1/messages/batches", json={"requests": [areq("a")]})
    assert client.get("/v1/batches").json()["data"] == []
    assert len(client.get("/v1/messages/batches").json()["data"]) == 1


def test_anthropic_sdk_shapes(env):
    anthropic = pytest.importorskip("anthropic")
    client, _, _ = env
    sdk = anthropic.Anthropic(
        base_url="http://testserver", api_key="x", http_client=client
    )
    b = sdk.messages.batches.create(
        requests=[
            {
                "custom_id": "s1",
                "params": {
                    "model": "m",
                    "max_tokens": 5,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            }
        ]
    )
    drain()
    assert sdk.messages.batches.retrieve(b.id).processing_status == "ended"
    results = list(sdk.messages.batches.results(b.id))
    assert results[0].custom_id == "s1" and results[0].result.type == "succeeded"


def test_worker_dispatches_in_process_whatever_the_host_header(env, monkeypatch):
    """A submitter-chosen Host must never become the worker's destination (it carries the token)."""
    client, _, state = env
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "admin-secret")
    seen: list[str] = []
    runner = batches_router.runner
    app = FastAPI()
    app.state.registry = registry()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        seen.append(request.headers.get("authorization", ""))
        return {"id": "chatcmpl-1", "choices": [{"message": {"content": "ok"}}]}

    runner.app = app
    runner.client_factory = batches_router._default_client
    fid = upload_batch_file(client, jsonl(chat_line("a")))
    r = client.post(
        "/v1/batches",
        json={
            "input_file_id": fid,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
        headers={
            "Host": "attacker.example:8080",
            "Authorization": "Bearer admin-secret",
        },
    )
    assert r.status_code == 200, r.text
    runner.app = app  # the route bound the bare test app; dispatch to the stub
    drain()
    assert seen == ["Bearer admin-secret"]
    rec = files_store.get_store().load_batch(r.json()["id"])
    assert "base_url" not in rec and rec["status"] == "completed"


def test_max_items_setting_caps_the_batch(env, monkeypatch):
    client, _, _ = env
    monkeypatch.setenv("YUNSHU_BATCH_MAX_ITEMS", "3")
    data = jsonl(*[chat_line(f"c{i}") for i in range(5)])
    b = create(client, upload_batch_file(client, data)).json()
    assert b["status"] == "failed"
    assert b["errors"]["data"][0]["code"] == "batch_request_limit_exceeded"


def test_batch_timeout_setting_reaches_the_worker_client(monkeypatch):
    monkeypatch.setattr(batches_router.runner, "app", object())
    monkeypatch.setenv("YUNSHU_BATCH_TIMEOUT", "7")
    c = batches_router._default_client("http://x", {})
    assert c.timeout.read == 7.0
    monkeypatch.setenv("YUNSHU_BATCH_TIMEOUT", "0")
    assert batches_router._default_client("http://x", {}).timeout.read is None


def _paused_503():
    return httpx.Response(
        503,
        headers={"Retry-After": "0"},
        json={"error": {"message": "Serving is paused for maintenance (t)"}},
    )


def _batch_of(client, *ids):
    reqs = [
        {"custom_id": c, "params": {"model": "m", "max_tokens": 4, "messages": []}}
        for c in ids
    ]
    r = client.post("/v1/messages/batches", json={"requests": reqs}, headers=ANTH)
    return r.json()["id"]


def test_paused_server_holds_the_batch(env):
    client, _calls, state = env
    answer = state["handler"]
    seen: list[str] = []

    def paused_three_times(request):
        rec = files_store.get_store().list_batches("anthropic")[0]
        seen.append(rec["status"])
        return _paused_503() if len(seen) <= 3 else answer(request)

    state["handler"] = paused_three_times
    bid = _batch_of(client, "one")
    drain()
    got = client.get(f"/v1/messages/batches/{bid}", headers=ANTH).json()
    assert got["request_counts"]["succeeded"] == 1
    assert got["request_counts"]["errored"] == 0
    assert seen == ["in_progress"] * 4


def test_no_line_starts_while_serving_is_paused(env, monkeypatch):
    client, calls, _state = env
    looks = iter([True, True, False, False])
    monkeypatch.setattr(batches_router.runner, "paused", lambda: next(looks, False))
    monkeypatch.setattr(batches_router, "PAUSE_POLL_SECONDS", 0)
    _batch_of(client, "one", "two")
    drain()
    assert len(calls) == 2 and next(looks, "spent") == "spent"


def test_cancel_during_a_pause_records_no_failure(env):
    client, _calls, state = env
    ids: list[str] = []

    def cancel_then_refuse(request):
        client.post(f"/v1/messages/batches/{ids[0]}/cancel", headers=ANTH)
        return _paused_503()

    state["handler"] = cancel_then_refuse
    ids.append(_batch_of(client, "one", "two"))
    drain()
    got = client.get(f"/v1/messages/batches/{ids[0]}", headers=ANTH).json()
    assert got["processing_status"] == "ended"
    assert got["request_counts"]["canceled"] == 2
    assert got["request_counts"]["errored"] == 0


def test_a_503_without_retry_after_still_fails_the_line(env):
    client, _calls, state = env
    state["handler"] = lambda r: httpx.Response(503, json={"error": {"message": "no"}})
    bid = _batch_of(client, "one")
    drain()
    got = client.get(f"/v1/messages/batches/{bid}", headers=ANTH).json()
    assert got["request_counts"]["errored"] == 1


def test_a_503_that_never_clears_fails_the_line_after_a_bounded_wait(env, monkeypatch):
    client, _calls, state = env
    monkeypatch.setattr(batches_router, "BUSY_GIVE_UP_SECONDS", 0.05)
    sent: list[int] = []

    def busy(request):
        sent.append(1)
        return httpx.Response(
            503, headers={"Retry-After": "0.02"}, json={"error": {"message": "busy"}}
        )

    state["handler"] = busy
    bid = _batch_of(client, "one", "two")
    drain()
    got = client.get(f"/v1/messages/batches/{bid}", headers=ANTH).json()
    assert got["processing_status"] == "ended"
    assert got["request_counts"]["errored"] == 2
    assert 2 < len(sent) < 20


@pytest.mark.parametrize("ending", ["completed", "cancelled"])
def test_disk_full_while_finalizing_is_retried(env, monkeypatch, ending):
    client, _calls, _state = env
    monkeypatch.setattr(batches_router, "FINALIZE_RETRY_SECONDS", 0)
    line = b'{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{}}\n'
    two = line + line.replace(b'"1"', b'"2"')
    fid = client.post(
        "/v1/files",
        data={"purpose": "batch"},
        files={"file": ("in.jsonl", two, "application/jsonl")},
    ).json()["id"]
    bid = client.post(
        "/v1/batches",
        json={
            "input_file_id": fid,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
    ).json()["id"]
    store = files_store.get_store()
    put, fails = store.put, [OSError(28, "No space left on device")]

    def full_once(*a, **kw):
        if fails:
            raise fails.pop()
        return put(*a, **kw)

    monkeypatch.setattr(store, "put", full_once)
    if ending == "cancelled":  # after the first line, so there is a result to store
        answer = _state["handler"]

        def cancel_then_answer(request):
            client.post(f"/v1/batches/{bid}/cancel")
            return answer(request)

        _state["handler"] = cancel_then_answer
    drain()
    got = client.get(f"/v1/batches/{bid}").json()
    assert got["status"] == ending and not fails
    if ending == "completed":
        assert (
            client.get(f"/v1/files/{got['output_file_id']}/content").text.count(
                "custom_id"
            )
            == 2
        )


def _openai_batch_of_one(client):
    line = b'{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{}}\n'
    fid = client.post(
        "/v1/files",
        data={"purpose": "batch"},
        files={"file": ("in.jsonl", line, "application/jsonl")},
    ).json()["id"]
    return client.post(
        "/v1/batches",
        json={
            "input_file_id": fid,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
    ).json()["id"]


def test_a_result_file_refused_for_room_keeps_the_answers(env, monkeypatch):
    client, _calls, _state = env
    bid = _openai_batch_of_one(client)
    later = _openai_batch_of_one(client)
    store = files_store.get_store()
    store.max_total_bytes = 1  # no room for any result file
    monkeypatch.setattr(store, "gc", lambda: None)
    monkeypatch.setattr(files_store, "get_store", lambda: store)
    monkeypatch.setattr(batches_router, "get_store", lambda: store)
    drain()  # returns: a blocked batch does not hold up the queue
    for b in (bid, later):
        got = client.get(f"/v1/batches/{b}").json()
        assert got["status"] == "finalizing"
        assert got["errors"]["data"][0]["code"] == "storage_quota_exceeded"
        assert "cancel" in got["errors"]["data"][0]["message"]
    # room again: the retry stores the answers
    store.max_total_bytes = 0
    store.update_batch(bid, retry_at=0)
    drain()
    got = client.get(f"/v1/batches/{bid}").json()
    assert got["status"] == "completed" and got["errors"] is None
    assert "custom_id" in client.get(f"/v1/files/{got['output_file_id']}/content").text
    # or the user gives the other one up
    r = client.post(f"/v1/batches/{later}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"


@pytest.mark.parametrize("fails_after_writing", [False, True])
def test_an_answer_that_cannot_be_written_is_not_generated_again(
    env, monkeypatch, fails_after_writing
):
    client, calls, _state = env
    monkeypatch.setattr(batches_router, "FINALIZE_RETRY_SECONDS", 0)
    bid = _batch_of(client, "one")
    store = files_store.get_store()
    append, fails = store.append_line, [1, 1]

    def full_twice(*a):
        if not fails:
            return append(*a)
        fails.pop()
        if fails_after_writing:  # e.g. the fsync failed
            append(*a)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(store, "append_line", full_twice)
    drain()
    got = client.get(f"/v1/messages/batches/{bid}", headers=ANTH).json()
    assert got["request_counts"]["succeeded"] == 1
    assert len(calls) == 1
    results = client.get(f"/v1/messages/batches/{bid}/results", headers=ANTH).text
    assert results.count('"custom_id"') == 1


def test_counts_come_from_the_stored_answers(env, monkeypatch):
    client, _calls, _state = env
    bid = _batch_of(client, "one", "two")
    store = files_store.get_store()
    update = store.update_batch

    def lose_counts(batch_id, **fields):
        if set(fields) == {"counts"}:
            raise OSError(28, "No space left on device")
        return update(batch_id, **fields)

    monkeypatch.setattr(store, "update_batch", lose_counts)
    drain()
    got = client.get(f"/v1/messages/batches/{bid}", headers=ANTH).json()
    assert got["request_counts"]["succeeded"] == 2


def test_a_restart_inside_the_retry_wait_resumes_the_batch(env, monkeypatch):
    client, _calls, _state = env
    bid = _batch_of(client, "one")
    store = files_store.get_store()
    store.update_batch(bid, status="finalizing", retry_at=time.time() + 30)
    started = []
    monkeypatch.setattr(
        batches_router.runner, "ensure_started", lambda: started.append(1)
    )
    batches_router.start_runner()
    assert started


def test_a_finished_openai_batch_keeps_only_its_result_files(env):
    client, _calls, _state = env
    bid = _openai_batch_of_one(client)
    drain()
    got = client.get(f"/v1/batches/{bid}").json()
    assert got["status"] == "completed" and got["output_file_id"]
    store = files_store.get_store()
    assert not any(store.batch_file(bid, k).exists() for k in ("in", "out", "err"))
    assert client.get(f"/v1/files/{got['output_file_id']}/content").status_code == 200


def test_large_batch_file_work_leaves_the_event_loop_free(env, monkeypatch):
    client, _calls, _state = env
    on_loop: dict[str, bool] = {}

    def watch(owner, name):
        real = getattr(owner, name)

        def wrapped(*a, **kw):
            try:
                asyncio.get_running_loop()
                on_loop[name] = True
            except RuntimeError:
                on_loop[name] = False
            return real(*a, **kw)

        monkeypatch.setattr(owner, name, wrapped)

    watch(batches_router, "_validate_openai_input")
    watch(batches_router, "_link_input")
    watch(batches_router.runner, "_finalize")
    _openai_batch_of_one(client)
    drain()
    assert on_loop == dict.fromkeys(
        ("_validate_openai_input", "_link_input", "_finalize"), False
    )


@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_a_cancel_that_meets_the_end_of_a_batch_keeps_the_results(
    env, monkeypatch, api
):
    """The batch finishes (in its worker thread) after the cancel route has read it."""
    client, _calls, _state = env
    store = files_store.get_store()
    if api == "openai":
        bid = _openai_batch_of_one(client)
        getter, url = "_openai_get", f"/v1/batches/{bid}/cancel"
    else:
        bid = _batch_of(client, "one")
        getter, url = "_anth_get", f"/v1/messages/batches/{bid}/cancel"
    store.append_line(
        bid, "out", {"custom_id": "1", "result": {"type": "succeeded", "message": {}}}
    )
    read = getattr(batches_router, getter)

    def read_then_finish(*a):
        stale = read(*a)
        batches_router.runner._finalize(store, store.load_batch(bid), [], "completed")
        return stale

    monkeypatch.setattr(batches_router, getter, read_then_finish)
    r = client.post(url, headers=ANTH if api == "anthropic" else {})
    assert r.status_code == (409 if api == "openai" else 400)
    rec = store.load_batch(bid)
    assert rec["status"] == "completed" and rec["counts"]["succeeded"] == 1
    if api == "openai":
        assert rec["output_file_id"]


def test_a_batch_given_up_during_a_retry_stays_cancelled(env, monkeypatch):
    client, _calls, _state = env
    bid = _openai_batch_of_one(client)
    store = files_store.get_store()
    store.append_line(bid, "out", {"custom_id": "1"})
    store.update_batch(bid, status="finalizing", errors={"data": []})
    put = store.put

    def put_while_the_user_cancels(*a, **kw):
        assert client.post(f"/v1/batches/{bid}/cancel").status_code == 200
        return put(*a, **kw)

    monkeypatch.setattr(store, "put", put_while_the_user_cancels)
    batches_router.runner._finalize(store, store.load_batch(bid), [], "completed")
    assert store.load_batch(bid)["status"] == "cancelled"
    assert store.batch_file(bid, "out").exists()


@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_cancel_when_record_disappears_after_lookup(env, monkeypatch, api):
    client, _, _ = env
    store = files_store.get_store()
    rec = {"id": "batch_race", "api": api, "status": "in_progress"}
    monkeypatch.setattr(store, "load_batch", lambda bid: rec)
    monkeypatch.setattr(store, "change_batch", lambda bid, change: (None, False))
    path = (
        "/v1/batches/batch_race/cancel"
        if api == "openai"
        else "/v1/messages/batches/batch_race/cancel"
    )
    response = client.post(path, headers=ANTH if api == "anthropic" else {})
    assert response.status_code == 404


def test_openai_input_is_shared_and_survives_file_deletion(env):
    client, _, _ = env
    raw = jsonl(chat_line("a"))
    fid = upload_batch_file(client, raw)
    store = files_store.get_store()
    store.max_total_bytes = len(raw)
    result = create(client, fid)
    assert result.status_code == 200
    bid = result.json()["id"]
    assert store.held_bytes() == len(raw)
    assert (
        store.batch_file(bid, "in").stat().st_ino == store.blob_path(fid).stat().st_ino
    )
    store.delete(fid)
    assert store.held_bytes() == len(raw)
    assert store.read_lines(bid, "in")[0]["custom_id"] == "a"


@pytest.mark.asyncio
async def test_cleanup_runs_while_runner_is_busy(monkeypatch):
    runner = batches_router.BatchJobRunner()
    collected = asyncio.Event()
    loop = asyncio.get_running_loop()
    store = files_store.get_store()
    monkeypatch.setattr(store, "gc", lambda: loop.call_soon_threadsafe(collected.set))

    async def busy():
        await asyncio.Event().wait()

    monkeypatch.setattr(runner, "_run", busy)
    runner.ensure_started()
    try:
        await asyncio.wait_for(collected.wait(), 2)
    finally:
        await runner.stop()


def test_gc_keeps_new_link_to_old_upload(env):
    import os

    client, _, _ = env
    fid = upload_batch_file(client, jsonl(chat_line("a")))
    store = files_store.get_store()
    old = time.time() - 3600
    os.utime(store.blob_path(fid), (old, old))
    rec = {"id": files_store.new_id("batch")}
    batches_router._link_input(store, rec, fid, [chat_line("a")])
    store.gc()
    assert store.batch_file(rec["id"], "in").exists()


@pytest.mark.parametrize("missing", [True, False])
def test_incomplete_batch_input_fails(env, missing):
    client, calls, _ = env
    fid = upload_batch_file(client, jsonl(chat_line("a"), chat_line("b")))
    bid = create(client, fid).json()["id"]
    path = files_store.get_store().batch_file(bid, "in")
    path.unlink()
    if not missing:
        path.write_bytes(jsonl(chat_line("a")))
    drain()
    rec = files_store.get_store().load_batch(bid)
    assert rec["status"] == "failed"
    assert "input" in rec["errors"]["data"][0]["message"].lower()
    assert not calls


def test_batch_copies_input_when_hard_links_unsupported(env, monkeypatch):
    client, calls, _ = env
    fid = upload_batch_file(client, jsonl(chat_line("a")))

    def unsupported(*args):
        raise OSError("hard links unsupported")

    monkeypatch.setattr(batches_router.os, "link", unsupported)
    result = create(client, fid)
    assert result.status_code == 200
    drain()
    assert (
        files_store.get_store().load_batch(result.json()["id"])["status"] == "completed"
    )
    assert len(calls) == 1


def test_batch_rejects_non_utf8_input_line(env):
    client, calls, _ = env
    raw = jsonl(chat_line("a"), chat_line("b")).replace(b"hi", b"\xff", 1)
    result = create(client, upload_batch_file(client, raw)).json()
    assert result["status"] == "failed"
    assert result["errors"]["data"][0]["line"] == 1
    assert result["errors"]["data"][0]["code"] == "invalid_utf8"
    drain()
    assert not calls


def test_a_cancel_while_the_runner_takes_the_batch_up_is_kept(env, monkeypatch):
    """The check of 12-25: a batch cancelled right after its creation ran every line and ended "completed". The runner
    reads the input off the loop first, then marked the batch in progress over the cancel."""
    client, calls, _state = env
    bid = create(
        client, upload_batch_file(client, jsonl(chat_line("a"), chat_line("b")))
    ).json()["id"]
    store = files_store.get_store()
    read = type(store).read_lines

    def cancelled_while_reading(self, batch_id, kind):
        if kind == "in":
            self.change_batch(batch_id, batches_router._cancel_fields)
        return read(self, batch_id, kind)

    monkeypatch.setattr(type(store), "read_lines", cancelled_while_reading)
    asyncio.run(batches_router.runner.process(bid))
    assert client.get(f"/v1/batches/{bid}").json()["status"] == "cancelled"
    assert calls == []
