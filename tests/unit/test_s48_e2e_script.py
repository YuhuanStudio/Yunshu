"""The judging helpers of scripts/research/s48_e2e.py (no server, no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "s48_e2e", Path(__file__).parents[2] / "scripts/research/s48_e2e.py"
)
e2e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2e)


def test_judge_search_fails_closed():
    assert e2e.judge_search("台北 26°C 多雲 [1]", 1, True) is None
    assert e2e.judge_search("台北 26 度", 1, False) == "no web search ran"
    assert e2e.judge_search("台北 26 度", 0, True) == "no citation in the reply"
    assert "temperature" in e2e.judge_search("多雲", 1, True)


def test_chat_stream_summary():
    events = e2e.sse_events(
        'data: {"choices":[{"delta":{"content":"a"}}],"x_yunshu":{"web_search":{"status":"searching"}}}\n\n'
        'data: {"choices":[{"delta":{"content":"b","annotations":[{"type":"url_citation"}]}}]}\n\n'
        "data: [DONE]\n\n"
    )
    s = e2e.chat_stream_summary(events)
    assert s["content"] == "ab" and len(s["annotations"]) == 1 and len(s["search"]) == 1


def test_pdf_has_the_code_word_in_its_text_layer():
    pypdf = pytest.importorskip("pypdf")
    import io

    pages = pypdf.PdfReader(io.BytesIO(e2e.make_pdf())).pages
    assert e2e.CODE_WORD in pages[0].extract_text()
    assert e2e.judge_pdf(f"it is {e2e.CODE_WORD}") is None
    assert e2e.judge_pdf("unknown") is not None


def test_server_env_is_isolated_and_unauthenticated(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "machine-token")
    monkeypatch.setenv("YUNSHU_API_KEY", "machine-key")
    monkeypatch.setenv("HOME", "/Users/someone")
    env = e2e.isolated_env(str(tmp_path / "home"), "/py")
    assert env["HOME"] == str(tmp_path / "home") and (tmp_path / "home").is_dir()
    assert env["YUNSHU_AUTH_DISABLED"] == "1" and env["PYTHONPATH"] == "/py"
    assert "YUNSHU_AUTH_TOKEN" not in env and "YUNSHU_API_KEY" not in env


def test_app_with_that_environment_answers_without_a_key(tmp_path, monkeypatch):
    """The dry check: the gateway built with the isolated environment (auth disabled, nothing from the machine) serves
    /v1/models to a caller with no Authorization header instead of a 401."""
    from fastapi.testclient import TestClient

    for k, v in e2e.isolated_env(str(tmp_path / "home"), "/py").items():
        if k.startswith("YUNSHU_"):
            monkeypatch.setenv(k, v)
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    from yunshu_gateway.main import create_app

    r = TestClient(create_app()).get("/v1/models")
    assert r.status_code != 401, r.text


def test_no_weather_provider_row_is_its_own_failure():
    ok = [{"query": "台北", "weather_row": True}]
    bad = [{"query": "台北天氣", "weather_row": False}]
    assert e2e.judge_search("台北 26°C [1]", 1, True, ok) is None
    assert (
        e2e.judge_search("多雲", 1, True, bad)
        == "no weather provider row for a weather question"
    )
    assert e2e.judge_search("多雲", 1, True, []) == (
        "no weather provider row for a weather question"
    )
    assert e2e.judge_search("x", 0, False, bad) == "no web search ran"


def test_search_trace_record_and_read(tmp_path):
    import asyncio
    import importlib.util
    import json as j
    from pathlib import Path
    from types import SimpleNamespace as NS

    spec = importlib.util.spec_from_file_location(
        "s48_search_trace",
        Path(__file__).parents[2] / "scripts/research/s48_search_trace.py",
    )
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    prov = NS(
        providers=[
            NS(name="wttr_in", accepts=lambda q: True),
            NS(name="g", accepts=lambda q: False),
        ],
    )
    path = tmp_path / "t.jsonl"

    async def fake(q, **kw):
        return "metasearch", [NS(url=f"https://x/{i}", title=f"t{i}") for i in range(7)]

    traced = tr.wrap(fake, lambda: prov, str(path))
    asyncio.run(traced("台北天氣"))
    rec = j.loads(path.read_text())
    assert rec["query"] == "台北天氣" and rec["accepting"] == ["wttr_in"]
    assert rec["weather_row"] is False and len(rec["urls"]) == 5
    assert e2e.read_trace(str(path))[0]["query"] == "台北天氣"
    assert e2e.read_trace(str(path), 1) == []


def test_weather_row_is_judged_by_the_row_url():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "s48_search_trace2",
        Path(__file__).parents[2] / "scripts/research/s48_search_trace.py",
    )
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    assert tr.is_weather_row("https://wttr.in/25.0531,121.5264")
    assert tr.is_weather_row("https://open-meteo.com/en/docs#latitude=1")
    assert not tr.is_weather_row("https://zh.wikipedia.org/wiki/wttr.in")
    assert not tr.is_weather_row("https://evilwttr.in/x")
    assert e2e.is_weather_url("https://wttr.in/x")


def test_empty_answer_names_the_stop_reason():
    calls = [{"weather_row": True}]
    assert (
        e2e.judge_search("", 0, True, calls, "max_output_tokens")
        == "empty answer, the response says it stopped: max_output_tokens"
    )
    assert e2e.judge_search("", 0, True, calls) == "no citation in the reply"
    assert e2e.THINKING_BUDGET >= 2000
