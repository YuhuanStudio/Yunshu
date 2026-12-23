"""The model `launch`, `chat` and the other clients use when none is named (B-036)."""

from __future__ import annotations

import httpx
import pytest
from typer.testing import CliRunner

from yunshu_cli import app
from yunshu_cli._client import Gateway, pick_model


def _m(mid, kind="chat"):
    return {"id": mid, "yunshu": {"kind": kind}}


LISTED = [
    _m("Qwen3-Embedding", "embedding"),
    _m("Qwen3.8-27B", "vlm"),
    _m("Qwen4-35B", "chat"),
    _m("Transcribe", "asr"),
]


def _server(monkeypatch, status):
    def get(url, **kw):
        req = httpx.Request("GET", url)
        if url.endswith("/v1/models"):
            return httpx.Response(200, json={"data": LISTED}, request=req)
        return httpx.Response(status[0], json=status[1], request=req)

    monkeypatch.setattr(httpx, "get", get)


def test_the_loaded_chat_model_wins(monkeypatch):
    rows = [
        {"id": "Qwen3-Embedding", "loaded": True},
        {"id": "Qwen4-35B", "loaded": True},
    ]
    _server(monkeypatch, (200, {"models": rows}))
    assert Gateway("http://127.0.0.1:18999").default_model() == "Qwen4-35B"


def test_without_the_status_route_a_chat_model_is_still_chosen(monkeypatch):
    _server(monkeypatch, (403, {"detail": "no"}))
    assert Gateway("http://127.0.0.1:18999").default_model() == "Qwen3.8-27B"


def test_a_model_that_cannot_chat_is_never_picked():
    assert pick_model([_m("Qwen3-Embedding", "embedding")]) is None
    assert pick_model([{"id": "other-server-model"}]) == "other-server-model"


@pytest.mark.parametrize(
    ("command", "sent"),
    [
        (["complete", "hi"], "Qwen3.8-27B"),
        (["tokenize", "hi"], "Qwen3.8-27B"),
        (["embed", "hi"], "Qwen3-Embedding"),
        (["rerank", "q", "d"], "Qwen3-Embedding"),
        (["transcribe", "FILE"], "Transcribe"),
        (["ocr", "FILE"], "Qwen3.8-27B"),
    ],
)
def test_commands_send_a_model_the_server_has(monkeypatch, tmp_path, command, sent):
    """--model defaulted to "local" (and to one image checkpoint), which a server with several
    models does not have."""
    (tmp_path / "f").write_bytes(b"0")
    _server(monkeypatch, (200, {"models": []}))
    bodies = []

    def post(url, **kw):
        bodies.append(kw.get("json") or kw.get("data"))
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    args = [str(tmp_path / "f") if a == "FILE" else a for a in command]
    CliRunner().invoke(app, [*args, "--url", "http://127.0.0.1:18999"])
    assert bodies and bodies[0]["model"] == sent


def test_a_task_the_server_has_no_model_for_is_said(monkeypatch, tmp_path):
    _server(monkeypatch, (200, {"models": []}))
    r = CliRunner().invoke(
        app,
        [
            "image",
            "cat",
            "-o",
            str(tmp_path / "c.png"),
            "--url",
            "http://127.0.0.1:18999",
        ],
    )
    assert r.exit_code == 1 and "no image model" in " ".join(r.output.split())


def test_the_only_model_of_a_single_model_server_is_used():
    assert pick_model([_m("m")], [], ("embedding",)) == "m"
