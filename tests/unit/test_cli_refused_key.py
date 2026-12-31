"""After the first API key a command on the same Mac is refused: every command then says what to do."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from typer.testing import CliRunner

from yunshu_cli import app


@pytest.fixture
def guarded():
    class Refuses(BaseHTTPRequestHandler):
        def _answer(self):
            body = json.dumps(
                {"error": {"message": "Missing or invalid Authorization header"}}
            ).encode()
            self.send_response(401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _answer  # noqa: N815
        do_POST = _answer  # noqa: N815

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Refuses)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


COMMANDS = {
    "complete": ["complete", "Hi", "--url"],
    "tokenize": ["tokenize", "hi", "--url"],
    "voices": ["voices", "--url"],
    "model list": ["model", "list", "--url"],
}


@pytest.mark.parametrize("name", COMMANDS)
def test_a_refused_command_names_the_way_out(name, guarded, monkeypatch):
    for var in ("YUNSHU_API_KEY", "YUNSHU_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    run = CliRunner().invoke(app, [*COMMANDS[name], guarded])
    said = " ".join(run.output.split())
    assert run.exit_code == 1, said
    assert "export YUNSHU_API_KEY=" in said and "yunshu keys create" in said
    assert "--model" not in said and "developer.mozilla" not in said


def test_a_wrong_key_is_not_told_to_set_one(guarded, monkeypatch):
    monkeypatch.setenv("YUNSHU_API_KEY", "ysk-wrong")
    run = CliRunner().invoke(app, ["complete", "Hi", "--url", guarded])
    said = " ".join(run.output.split())
    assert "did not accept this API key" in said and "ysk-wrong" not in said
