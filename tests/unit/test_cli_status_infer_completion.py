"""`yunshu status`, the infer-style client commands and `completion`: no network, no model.

httpx.get / httpx.post are replaced with canned responses, so the tests check what
each command sends (path, body, auth header) and how it reports success and failure.
"""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

from yunshu_cli import _output, app
from yunshu_cli.status import _fmt

runner = CliRunner()
URL = "http://engine.test:8000"


@pytest.fixture(autouse=True)
def _a_named_model(monkeypatch):
    """What the server lists is test_cli_default_model's subject, not this file's."""
    monkeypatch.setattr(
        "yunshu_cli.infer._model", lambda url, model, *kinds: model or "local"
    )


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_GATEWAY_URL", raising=False)
    monkeypatch.setattr(_output, "_json_mode", False)
    yield
    _output._json_mode = False


def _resp(status=200, body=None, text=None):
    req = httpx.Request("GET", URL)
    if text is not None:
        return httpx.Response(status, text=text, request=req)
    return httpx.Response(status, json=body, request=req)


class Net:
    """Records requests and answers from a {path: response-or-exception} table."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, url, **kw):
        path = url.removeprefix(URL)
        self.calls.append((path, kw))
        out = self.routes[path]
        if isinstance(out, Exception):
            raise out
        return out


def _install(monkeypatch, routes):
    net = Net(routes)
    monkeypatch.setattr(httpx, "get", net)
    monkeypatch.setattr(httpx, "post", net)
    return net


# ── status ────────────────────────────────────────────────────────────────


def test_fmt_scales_bytes_through_the_units():
    assert _fmt(512) == "512.0 B"
    assert _fmt(2048) == "2.0 KB"
    assert _fmt(3 * 1024**3) == "3.0 GB"
    assert _fmt(5 * 1024**5) == "5.0 PB"


STATUS_ROUTES = {
    "/health": _resp(body={"engine": {"loaded": True}}),
    "/v1/yunshu/status": _resp(
        body={
            "memory": {"active_bytes": 1024**3, "total_bytes": 8 * 1024**3},
            "requests": {"active": 1, "queued": 2},
            "models": [{"id": "qwen-27b", "loaded": True}],
        }
    ),
    "/v1/models": _resp(body={"data": [{"id": "qwen-27b"}]}),
}


def test_status_json_collects_health_status_and_models(monkeypatch):
    _install(monkeypatch, dict(STATUS_ROUTES))
    r = runner.invoke(app, ["--json", "status", "--url", URL])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["healthy"] is True and out["url"] == URL
    assert out["models"] == ["qwen-27b"] and out["serving_paused"] is None
    assert out["status"]["requests"]["active"] == 1


def test_status_human_output_shows_a_summary_and_loaded_model(monkeypatch):
    _install(monkeypatch, dict(STATUS_ROUTES))
    r = runner.invoke(app, ["status", "--url", URL])
    assert r.exit_code == 0, r.output
    assert "Healthy" in r.output and "qwen-27b" in r.output
    assert "Loaded" in r.output and "1 active, 2 queued" in r.output
    assert "1.0 GB / 8.0 GB" in r.output


def test_status_sends_the_bearer_token(monkeypatch):
    monkeypatch.setenv("YUNSHU_API_KEY", "s3cret")
    net = _install(monkeypatch, dict(STATUS_ROUTES))
    assert runner.invoke(app, ["status", "--url", URL]).exit_code == 0
    sent = {p: kw.get("headers") for p, kw in net.calls}
    assert sent["/v1/yunshu/status"] == {"Authorization": "Bearer s3cret"}
    assert sent["/v1/models"] == {"Authorization": "Bearer s3cret"}


@pytest.mark.parametrize(
    "routes",
    [
        {"/health": _resp(body={"serving": "paused"})},
        {
            "/v1/yunshu/status": _resp(
                body={"serving_paused": {"reason": "quant run", "retry_after_s": 60}}
            )
        },
    ],
)
def test_a_paused_server_is_not_healthy(monkeypatch, routes):  # B-038
    _install(monkeypatch, dict(STATUS_ROUTES) | routes)
    out = json.loads(runner.invoke(app, ["--json", "status", "--url", URL]).stdout)
    assert out["healthy"] is False and out["serving_paused"] is not None
    r = runner.invoke(app, ["status", "--url", URL])
    assert "Paused" in r.output and "Healthy" not in r.output


def test_refused_details_are_said(monkeypatch):  # B-090
    no = _resp(401, body={"detail": "no"})
    _install(
        monkeypatch,
        dict(STATUS_ROUTES) | {"/v1/yunshu/status": no, "/v1/models": no},
    )
    r = runner.invoke(app, ["status", "--url", URL])
    assert r.exit_code == 0 and "asks for an API key (401)" in r.output, r.output
    assert "Healthy" not in r.output and "could not be read" in r.output


def test_status_unreachable_server_exits_1_with_a_hint(monkeypatch):
    _install(monkeypatch, {"/health": httpx.ConnectError("refused")})
    r = runner.invoke(app, ["--json", "status", "--url", URL])
    assert r.exit_code == 1
    err = json.loads(r.stdout)
    assert (
        "yunshu serve" in err["error"] and "--url" in err["error"] and err["url"] == URL
    )


def test_status_survives_a_failing_status_route(monkeypatch):
    routes = dict(STATUS_ROUTES) | {"/v1/yunshu/status": httpx.ReadTimeout("slow")}
    _install(monkeypatch, routes)
    r = runner.invoke(app, ["--json", "status", "--url", URL])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["status"] == {} and out["details_error"]


# ── infer-style client commands ─────────────────────────────────────────────


def test_complete_posts_a_chat_request_with_system_prompt(monkeypatch):
    net = _install(
        monkeypatch,
        {
            "/v1/chat/completions": _resp(
                body={
                    "model": "m",
                    "choices": [
                        {"message": {"content": "hello"}, "finish_reason": "stop"}
                    ],
                    "usage": {"total_tokens": 5},
                }
            )
        },
    )
    r = runner.invoke(
        app,
        [
            "--json",
            "complete",
            "hi",
            "--url",
            URL,
            "-s",
            "be brief",
            "--max-tokens",
            "9",
        ],
    )
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["text"] == "hello" and out["finish_reason"] == "stop"
    (_, kw) = net.calls[0]
    assert kw["json"]["max_tokens"] == 9
    assert kw["json"]["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]


def test_tokenize_reports_a_count_and_embed_the_dimension(monkeypatch):
    _install(
        monkeypatch,
        {
            "/v1/tokenize": _resp(body={"count": 4, "tokens": [1, 2, 3, 4]}),
            "/v1/embeddings": _resp(
                body={"model": "e", "data": [{"embedding": [0.5, 0.25, 0.125]}]}
            ),
        },
    )
    r = runner.invoke(app, ["tokenize", "four tokens here", "--url", URL])
    assert r.exit_code == 0 and "tokens: 4" in r.output
    r = runner.invoke(app, ["--json", "embed", "x", "--url", URL])
    assert json.loads(r.stdout)["dim"] == 3


def test_rerank_passes_top_n_only_when_given(monkeypatch):
    net = _install(
        monkeypatch,
        {"/v1/rerank": _resp(body={"results": [{"index": 1, "relevance_score": 0.9}]})},
    )
    runner.invoke(app, ["--json", "rerank", "q", "a", "b", "--url", URL])
    runner.invoke(
        app, ["--json", "rerank", "q", "a", "b", "--url", URL, "--top-n", "1"]
    )
    assert "top_n" not in net.calls[0][1]["json"]
    assert net.calls[1][1]["json"]["top_n"] == 1


def test_server_errors_use_the_error_message_and_a_nonzero_exit(monkeypatch):
    _install(
        monkeypatch,
        {"/v1/chat/completions": _resp(429, body={"error": {"message": "queue full"}})},
    )
    r = runner.invoke(app, ["--json", "complete", "hi", "--url", URL])
    assert r.exit_code == 1
    err = json.loads(r.stdout)
    assert "queue full" in err["error"] and err["status"] == 429


def test_unreachable_server_and_odd_bodies_fail_cleanly(monkeypatch):
    _install(monkeypatch, {"/v1/tokenize": httpx.ConnectError("refused")})
    r = runner.invoke(app, ["--json", "tokenize", "x", "--url", URL])
    assert r.exit_code == 1 and "yunshu serve" in json.loads(r.stdout)["error"]

    _install(monkeypatch, {"/v1/chat/completions": _resp(text="<html>oops</html>")})
    r = runner.invoke(app, ["--json", "complete", "x", "--url", URL])
    assert r.exit_code == 1 and "non-JSON" in json.loads(r.stdout)["error"]

    _install(monkeypatch, {"/v1/chat/completions": _resp(body={"choices": []})})
    r = runner.invoke(app, ["--json", "complete", "x", "--url", URL])
    assert (
        r.exit_code == 1
        and "Unexpected response shape" in json.loads(r.stdout)["error"]
    )


def test_speak_refuses_a_json_error_body_instead_of_writing_it_as_audio(
    monkeypatch, tmp_path
):
    bad = httpx.Response(
        200,
        json={"detail": "no tts"},
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", URL),
    )
    _install(monkeypatch, {"/v1/audio/speech": bad})
    out = tmp_path / "a.wav"
    r = runner.invoke(app, ["--json", "speak", "hi", "-o", str(out), "--url", URL])
    assert r.exit_code == 1 and not out.exists()


def test_speak_writes_audio_and_picks_the_format_from_the_suffix(monkeypatch, tmp_path):
    audio = httpx.Response(
        200,
        content=b"RIFFdata",
        headers={"content-type": "audio/wav"},
        request=httpx.Request("POST", URL),
    )
    net = _install(monkeypatch, {"/v1/audio/speech": audio})
    out = tmp_path / "a.mp3"
    r = runner.invoke(app, ["--json", "speak", "hi", "-o", str(out), "--url", URL])
    assert r.exit_code == 0, r.output
    assert out.read_bytes() == b"RIFFdata"
    assert net.calls[0][1]["json"]["response_format"] == "mp3"
    assert json.loads(r.stdout)["bytes"] == 8


# ── completion ──────────────────────────────────────────────────────────────


def test_completion_script_is_generated_for_the_yunshu_command():
    r = runner.invoke(app, ["--json", "completion", "zsh"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["shell"] == "zsh"
    assert "_YUNSHU_COMPLETE" in out["script"]


def test_completion_rejects_other_shells_with_exit_2():
    r = runner.invoke(app, ["--json", "completion", "powershell"])
    assert r.exit_code == 2
    assert "zsh, bash or fish" in json.loads(r.stdout)["error"]


def test_health_probes_identify_themselves(monkeypatch):
    from yunshu_cli._client import Gateway
    from yunshu_cli.service import _healthy

    calls = []

    def get(url, **kwargs):
        calls.append(kwargs.get("headers", {}))
        return httpx.Response(
            200, json={"status": "ok"}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    assert Gateway(URL).health() == {"status": "ok"}
    assert _healthy(URL)
    assert all(headers.get("X-Yunshu-Internal") == "1" for headers in calls)


def test_status_names_a_drafter_that_stopped_working(monkeypatch):  # B-170
    alarm = {"model": "qwen-27b", "mode": "dflash", "acceptance": 0.2, "baseline": 0.6}
    body = {"drafter_alarms": [alarm]}
    _install(monkeypatch, dict(STATUS_ROUTES) | {"/v1/yunshu/status": _resp(body=body)})
    out = " ".join(runner.invoke(app, ["status", "--url", URL]).output.split())
    assert "Drafter: qwen-27b (dflash) accepted 20% of drafts, usually 60%" in out
