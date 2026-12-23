"""`tune spec` can ask the server it starts, and does not start one that cannot fit (B-092)."""

from __future__ import annotations

import subprocess

import httpx
import pytest

from yunshu_cli import tune
from yunshu_engine import spec_tune


class _Proc:
    pid = 0

    def poll(self):
        return None


def _server(monkeypatch, tmp_path, answer):
    started = {}

    def popen(cmd, env, **kw):
        started.update(env)
        return _Proc()

    monkeypatch.setattr(subprocess, "Popen", popen)

    def get(url, headers=None, **kw):
        ok = (headers or {}).get(
            "Authorization"
        ) == f"Bearer {started['YUNSHU_AUTH_TOKEN']}"
        return httpx.Response(answer if ok else 401, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    mode = spec_tune.Mode("off", "off", "x")
    return tune._Server(tmp_path, mode, 1, tmp_path / "log")


def test_a_configured_token_does_not_lock_the_run_out(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "the-users")
    _server(monkeypatch, tmp_path, 200).wait_ready()


def test_a_refusal_ends_the_wait_at_once(monkeypatch, tmp_path):
    server = _server(monkeypatch, tmp_path, 403)
    with pytest.raises(RuntimeError, match="403"):
        server.wait_ready()


def test_a_model_that_does_not_fit_is_said_before_loading(monkeypatch, tmp_path):
    (tmp_path / "w.safetensors").write_bytes(b"0" * 1000)
    from yunshu_engine import memory_admission

    asked, free = [], [500]
    monkeypatch.setattr(
        memory_admission,
        "host_room",
        lambda squeeze: asked.append(squeeze) or free[0],
    )
    assert "--force" in tune.memory_shortfall(tmp_path)
    free[0] = 10**9
    assert tune.memory_shortfall(tmp_path) == ""
    assert not any(asked)  # the running server's idle model is not room for a second
