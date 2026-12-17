"""CPU tests for the M3 sweep's job checks (scripts/research/m3sweep_jobs.py); the lane is test_verify_m3sweep.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests.support.harness_path import harness_path, use_harness

ROOT = Path(__file__).resolve().parents[2]
use_harness()

import m3sweep_jobs as jobs  # noqa: E402

from tests.support.wire_clients import Out  # noqa: E402


def _out(**kw):
    base = dict(finish="stop", prompt=5, completion=3, text="Hi")
    base.update(kw)
    return Out(**base)


def test_basic_ok_and_problems():
    assert jobs.check_case("basic", {"max_tokens": 32}, "chat", False, _out()) == []
    assert jobs.check_case("basic", {"max_tokens": 32}, "chat", False, _out(text=""))
    assert jobs.check_case(
        "basic", {"max_tokens": 4}, "chat", False, _out(completion=9)
    )
    assert jobs.check_case("basic", {}, "chat", False, _out(prompt=None))
    assert jobs.check_case("basic", {}, "chat", False, _out(finish="weird"))
    assert jobs.check_case("basic", {}, "chat", False, _out(cached=9))


def test_truncate_and_stop():
    assert (
        jobs.check_case(
            "truncate", {"max_tokens": 3}, "chat", False, _out(finish="length")
        )
        == []
    )
    assert jobs.check_case(
        "truncate", {"max_tokens": 3}, "chat", False, _out(finish="stop")
    )
    assert jobs.check_case("stop", {}, "chat", False, _out(text="hello"))
    assert (
        jobs.check_case("stop", {}, "chat", False, _out(text="hi", finish="length"))
        == []
    )


def test_tools_and_schema():
    call = [("get_weather", {"city": "Paris"})]
    ok = _out(finish="tool_calls", tools=call, text="")
    assert jobs.check_case("tool_required", {}, "chat", False, ok) == []
    assert jobs.check_case("tool_required", {}, "chat", False, _out())
    assert jobs.check_case(
        "tool_required", {}, "chat", False, _out(finish="stop", tools=call)
    )
    assert jobs.check_case("tool_none", {}, "chat", False, ok)
    assert jobs.check_case(
        "tool_serial", {}, "chat", False, _out(finish="tool_calls", tools=call * 2)
    )
    assert jobs.check_case("schema", {}, "chat", False, _out(text='{"a": 3}')) == []
    assert jobs.check_case("schema", {}, "chat", False, _out(text="nope"))


def test_stream_prompt_mismatch():
    assert jobs.compare_stream("basic", "chat", _out(prompt=5), _out(prompt=6))
    assert not jobs.compare_stream(
        "basic", "ollama_chat", _out(prompt=5), _out(prompt=6)
    )


def test_error_shapes():
    ok = {"error": {"message": "x", "type": "invalid_request_error"}}
    assert jobs.check_error("l", 400, ok, "openai") == []
    assert jobs.check_error("l", 200, ok, "openai")
    assert jobs.check_error("l", 400, {"detail": "x"}, "openai")
    anth = {"type": "error", "error": {"type": "invalid_request_error", "message": "m"}}
    assert jobs.check_error("l", 400, anth, "anthropic") == []
    assert jobs.check_error("l", 400, ok, "anthropic")


def test_pytest_summary_and_skips():
    assert jobs.parse_pytest_summary("x\n3 passed, 2 skipped in 1s") == (3, 0, 2)
    assert jobs.parse_pytest_summary("1 failed, 2 passed in 1s") == (2, 1, 0)
    assert jobs.parse_pytest_summary("no tests ran") is None
    txt = "SKIPPED [1] a.py:3: /m/Qwen2.5-3B-Instruct-4bit not available\nSKIPPED [1] b.py: other"
    assert len(jobs.skipped_models(txt, ["/x/Qwen2.5-3B-Instruct-4bit"])) == 1


def test_structural_session_judge():
    def row(k, cached=0, calls=(), text="", ended=True, inp=1000):
        return {
            "kind": "req",
            "req": k,
            "ended": ended,
            "text": text,
            "tool_calls": list(calls),
            "usage": {"input_tokens": inp, "cache_read_input_tokens": cached},
        }

    good = [row(1), row(2, cached=1000), row(3, cached=2000), row(4, cached=3000)]
    assert jobs.structural_session_problems(good, 3) == []
    assert jobs.structural_session_problems(good[:2], 3)
    assert jobs.structural_session_problems([*good[:3], row(4, text="<tool_call>")], 3)
    assert jobs.structural_session_problems([*good[:3], row(4, cached=10)], 3)
    bad_call = {"name": "Read", "input": "oops"}
    assert jobs.structural_session_problems([*good[:3], row(4, calls=[bad_call])], 3)


def test_lenient_conc_and_lock():
    out = "JUDGE FAIL: long/solo: wrong answer\nJUDGE FAIL: c2/short: differs from solo: a vs b\n"
    assert jobs.lenient_conc_problems(out, 1) == ["c2/short: differs from solo: a vs b"]
    assert jobs.lenient_conc_problems("RESULT PASS", 0) == []
    assert jobs.lenient_conc_problems("crash", 2)
    lock = '[[package]]\nname = "Open_AI"\nversion = "3.0"\n[[package]]\nname = "x"\nversion = "1"\n'
    locked = jobs.locked_versions(lock)
    assert locked == {"open-ai": "3.0", "x": "1"}
    assert jobs.lock_mismatches(locked, {"open-ai": "2.0", "x": "1", "y": "9"}) == {
        "open-ai": ("3.0", "2.0")
    }


def test_stop_sequence_is_stop_and_no_excused_failures():
    assert (
        jobs.check_case(
            "stop", {}, "messages", False, _out(finish="stop_sequence", text="hi")
        )
        == []
    )
    # a reply that reasoned is not checked for stop strings (they apply to the answer only)
    assert (
        jobs.check_case(
            "stop", {}, "completions", False, _out(text="hello", reasoning=2)
        )
        == []
    )
    assert jobs.check_case("stop", {}, "completions", False, _out(text="hello"))
    assert jobs.KNOWN_GAPS == {}
    assert (
        jobs.classify("tool_named/chat/json: forced tool call missing", False) is None
    )


def test_run_route_checks_records_pass_fail_skip(monkeypatch, tmp_path):
    import types

    import route_checks as rc

    def ok(c):
        pass

    def bad(c):
        rc.expect(False, "boom")

    def sk(c):
        rc.skip("no vision")

    monkeypatch.setattr(
        rc,
        "REGISTRY",
        {
            "a": rc.Check("a", ok, ("GET /a",)),
            "b": rc.Check("b", bad, ("GET /b",)),
            "c": rc.Check("c", sk, ("GET /c",)),
            "m": rc.Check("m", ok, ("GET /m",), "multi"),
        },
    )
    srv = types.SimpleNamespace(
        proc=types.SimpleNamespace(poll=lambda: None, returncode=None)
    )
    res = {"checks": {}, "failures": [], "_out": str(tmp_path / "o.json")}
    jobs.run_route_checks(object(), "main", None, res, srv)
    assert {k: v["status"] for k, v in res["checks"].items()} == {
        "a": "pass",
        "b": "fail",
        "c": "skip",
    }
    assert res["failures"] and "boom" in res["failures"][0]
    dead = types.SimpleNamespace(
        proc=types.SimpleNamespace(poll=lambda: 1, returncode=1)
    )
    res2 = {"checks": {}, "failures": [], "_out": str(tmp_path / "o2.json")}
    jobs.run_route_checks(object(), "main", None, res2, dead)
    assert all(v["status"] == "fail" for v in res2["checks"].values())  # fail closed


def test_error_shape_helpers():
    import route_checks as rc

    class R:
        def __init__(self, status, body):
            self.status_code, self._b = status, body
            self.text = json.dumps(body)

        def json(self):
            return self._b

    rc.err_ok(R(404, {"error": {"message": "m", "type": "t"}}), "openai")
    rc.err_ok(
        R(
            400,
            {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "m"},
            },
        ),
        "anthropic",
    )
    rc.err_ok(R(400, {"error": "msg"}), "ollama")
    for fam, r in [
        ("openai", R(404, {"detail": "x"})),
        ("openai", R(200, {"error": {"message": "m", "type": "t"}})),
        ("anthropic", R(400, {"error": {"message": "m", "type": "t"}})),
        ("ollama", R(400, {"error": {"message": "m"}})),
        ("openai", R(500, {"error": {"message": "", "type": "t"}})),
    ]:
        try:
            rc.err_ok(r, fam)
        except rc.Fail:
            continue
        raise AssertionError(f"accepted {fam} {r.text}")


def test_missing_base_dependency_triggers_env_sync():
    assert jobs.lock_mismatches(
        {"pypdf": "6.19.0", "optional": "1"}, {}, {"pypdf"}
    ) == {"pypdf": ("6.19.0", None)}


def test_admin_denied_check_removes_authenticated_client_defaults():
    import httpx
    import route_checks as rc

    seen = []

    def respond(request):
        seen.append(request)
        authorized = request.headers.get("Authorization") == "Bearer owner"
        return httpx.Response(
            400 if authorized else 401,
            json={
                "error": {
                    "message": "use model manager" if authorized else "unauthorized",
                    "type": "invalid_request_error"
                    if authorized
                    else "authentication_error",
                }
            },
        )

    with httpx.Client(
        base_url="http://test",
        headers={"Authorization": "Bearer owner", "x-api-key": "owner"},
        transport=httpx.MockTransport(respond),
    ) as http:
        rc.REGISTRY["models_admin_denied"].fn(
            rc.Ctx("http://test", "owner", "m", "text", http=http)
        )
    assert "authorization" not in seen[0].headers
    assert "x-api-key" not in seen[0].headers
    assert seen[1].headers["Authorization"] == "Bearer owner"


def test_audio_extra_declares_voice_recording_decoder():
    import tomllib

    from packaging.requirements import Requirement

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "soundfile" in {
        jobs.norm(Requirement(d).name)
        for d in project["optional-dependencies"]["audio"]
    }


def test_route_registry_initializes_multi_only_helpers_in_fresh_process():
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import m3sweep_jobs as jobs; assert jobs.route_registry(); from route_checks_tools import FakeBackend; assert FakeBackend",
        ],
        env={
            **__import__("os").environ,
            "PYTHONPATH": str(harness_path()) + ":" + str(ROOT / "python"),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_loopback_bypasses_any_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "example.org")
    monkeypatch.delenv("no_proxy", raising=False)
    jobs.bypass_proxy_for_loopback()
    jobs.bypass_proxy_for_loopback()  # idempotent
    import os

    assert os.environ["NO_PROXY"] == "example.org,127.0.0.1,localhost,::1"
    assert os.environ["no_proxy"] == "127.0.0.1,localhost,::1"


def test_video_host_reserved_address_detection(monkeypatch):
    import route_checks_agent_compat as ac

    def fake(ip):
        return lambda *a, **k: [(2, 1, 6, "", (ip, 443))]

    monkeypatch.setattr(ac.socket, "getaddrinfo", fake("198.18.0.27"))
    assert ac._resolves_reserved("h")
    monkeypatch.setattr(ac.socket, "getaddrinfo", fake("93.184.216.34"))
    assert not ac._resolves_reserved("h")

    def boom(*a, **k):
        raise OSError("no dns")

    monkeypatch.setattr(ac.socket, "getaddrinfo", boom)
    assert not ac._resolves_reserved("h")


def test_two_builds_of_one_pinned_commit_match_the_lock():
    """12-17: uv.lock carried mlx 0.32.5.dev20261214+14dc9c67, the M3 had dev20261213 of the same commit."""
    import m3sweep_jobs as mj

    assert mj.same_build("0.32.5.dev20261213+14dc9c67", "0.32.5.dev20261214+14dc9c67")
    assert not mj.same_build(
        "0.32.5.dev20261213+14dc9c67", "0.32.5.dev20261213+9898e992"
    )
    assert not mj.same_build("0.8.1", "0.8.4")
    assert (
        mj.lock_mismatches(
            {"mlx": "0.32.5.dev20261214+14dc9c67"},
            {"mlx": "0.32.5.dev20261213+14dc9c67"},
        )
        == {}
    )
