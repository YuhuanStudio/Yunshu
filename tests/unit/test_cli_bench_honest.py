"""`bench` measures the server, with prompts the prefix cache has not seen (B-087)."""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

from yunshu_cli import app

URL = "http://127.0.0.1:18999"


@pytest.fixture
def sent(monkeypatch):
    bodies: list = []

    def get(url, **kw):
        req = httpx.Request("GET", url)
        if url.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]}, request=req)
        memory = {"active_bytes": 2**34, "total_bytes": 2**36}
        return httpx.Response(200, json={"memory": memory, "models": []}, request=req)

    def post(url, **kw):
        bodies.append(kw["json"])
        return httpx.Response(
            200,
            json={"usage": {"completion_tokens": 4}},
            request=httpx.Request("POST", url),
        )

    async def apost(self, url, **kw):
        return post(url, **kw)

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx.AsyncClient, "post", apost)
    return bodies


def _prompts(bodies):
    return [b["messages"][0]["content"] for b in bodies]


@pytest.mark.parametrize("command", ["latency", "throughput"])
def test_every_request_has_a_prompt_of_its_own(sent, command):
    r = CliRunner().invoke(app, ["bench", command, "-n", "4", "--url", URL])
    assert r.exit_code == 0, r.output
    prompts = _prompts(sent)
    assert len({p[:32] for p in prompts}) == len(prompts) >= 4
    assert {b["model"] for b in sent} == {"m"}


def test_memory_is_the_servers(sent):
    r = CliRunner().invoke(app, ["--json", "bench", "memory", "--url", URL])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["active_bytes"] == 2**34
