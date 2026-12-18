"""SPEC-51: when the model searches the web — the deterministic parts.

The model-level numbers (recall on need-search, false-search rate, refusals per variant, on
Qwen4-35B-A3B-oQ4e-mtp) live in rsi/READY-S51.md and the commit message, not here: they need a
served model and are not deterministic. What is tested here is the machinery those numbers stand
on — the labelled trigger set as committed data, and the deterministic prompt assembly after the
ship decision (lead 12-18 mode split): the search keyword steer follows the request's thinking
mode (thinking ON — the model decides; thinking OFF — the steer steers round one), an explicit
"fetch <url>" always steers, no surface injects a date/usage note, and the announce-retry guard
fires unconditionally on announce-without-call turns.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIGGER_SET = ROOT / "scripts" / "research" / "data" / "websearch_trigger.jsonl"


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in TRIGGER_SET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ── the labelled set as data ────────────────────────────────────────────────


def test_the_labelled_set_is_large_balanced_and_multilingual():
    rows = _rows()
    assert len(rows) >= 120, "SPEC-51 rule 1: at least 120 user messages"
    labels = [r["label"] for r in rows]
    assert labels.count("search") >= 60 and labels.count("no-search") >= 60
    assert {r["lang"] for r in rows} == {"zh-TW", "zh-CN", "en", "ja"}
    for lang in ("zh-TW", "zh-CN", "en", "ja"):
        assert any(r["lang"] == lang and r["label"] == "search" for r in rows)
        assert any(r["lang"] == lang and r["label"] == "no-search" for r in rows)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "ids are the join key of the measurement rows"
    for r in rows:
        assert r["text"].strip() and r["reason"].strip(), f"{r['id']}: text and reason"


def test_the_complaint_examples_and_the_explicit_asks_are_in_the_set():
    """The two messages behind SPEC-51 (12-17): "今天好累" must be a no-search trap and
    "台北冷嗎" a search item — the misfire and the miss the keyword steer got wrong. The
    explicit-ask rows were the evidence for the _SEARCH_ASK delete decision (rule 3): under
    the measured winner they all fired model-initiated, so the gate is gone."""
    rows = _rows()
    texts = [r["text"] for r in rows]
    assert any("今天好累" in t for t in texts)
    assert any("台北冷嗎" in t for t in texts)
    explicit = [r for r in rows if "explicit search request" in r["reason"]]
    assert len(explicit) >= 8, "the _SEARCH_ASK delete decision needs its evidence rows"
    assert {r["lang"] for r in explicit} == {"zh-TW", "zh-CN", "en", "ja"}
    assert any("search the web" in t for t in texts)


# ── the verdict: the keyword steer is gone ─────────────────────────────────


def _defs(*kinds: str):
    from yunshu_gateway.server_tools.runtime import ServerToolDef

    return [ServerToolDef(fname=k, kind=k, description="", schema={}) for k in kinds]


def test_the_search_keyword_steer_is_gone():
    """SPEC-51 verdict (lead 12-18 ruling on the F result, rsi/READY-S51.md §9): the sharper
    tool description won both thinking worlds — on the thinking-off 139 rows F reached recall
    0.847 against the keyword steer's 0.819 with false-search 0.030 against its 0.373 — so the
    keyword steer is deleted: whether to search is the model's decision, guided by the
    description, in every mode. The "fetch <url>" steer is explicit intent and stays ungated.
    The C-variant note stays deleted."""
    from yunshu_gateway.server_tools import runtime

    defs = _defs("web_search", "web_fetch")
    asks = (
        "今天台北的天氣怎麼樣?",
        "search the web for the latest AI news",
        "查詢今日台北天氣",
    )
    for ask in asks:
        assert runtime.explicit_tool_request(ask, defs) is None, ask
    assert (
        runtime.explicit_tool_request("fetch https://example.com/news", defs)
        == "web_fetch"
    )
    assert runtime.explicit_tool_request("write a poem about autumn", defs) is None
    # the deleted machinery stays deleted
    assert not hasattr(runtime, "_SEARCH_ASK")
    assert not hasattr(runtime, "_FRESH_ASK")
    assert not hasattr(runtime, "search_steer_wanted")
    assert not hasattr(runtime, "web_search_note")


# ── prompt assembly after the ship decision ────────────────────────────────


def _responses_req(content: str = "write a poem about autumn"):
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    return ResponsesRequest(
        model="m",
        input=[{"type": "message", "role": "user", "content": content}],
        tools=[{"type": "web_search"}],
    )


def _first_input(req) -> dict:
    item = req.input[0]
    return {
        "role": getattr(item, "role", None) or item.get("role"),
        "content": getattr(item, "content", None) or item.get("content"),
    }


def test_the_responses_surface_injects_no_note_after_spec51():
    """The note was SPEC-51's C variant; the measured winner ships without it, so the
    responses/chat surface prepends nothing — the user's message stays the first input item
    even with web search declared."""
    from yunshu_gateway.server_tools.responses_loop import _inner_request

    defs = _defs("web_search")
    req = _responses_req()
    tools = [
        {"type": "function", "name": "web_search", "description": "", "parameters": {}}
    ]

    out = _inner_request(req, [], tools, True, defs=defs)
    assert _first_input(out)["role"] == "user"

    # a fetch-only declaration is unchanged too
    out = _inner_request(req, [], tools, True, defs=_defs("web_fetch"))
    assert _first_input(out)["role"] == "user"


def test_the_anthropic_surface_leaves_the_system_field_untouched_after_spec51():
    from yunshu_gateway.server_tools.anthropic_loop import _inner_request
    from yunshu_gateway.wire.parsers.anthropic import (
        AnthropicMessage,
        AnthropicMessagesRequest,
    )

    defs = _defs("web_search")
    tools = [{"name": "web_search", "description": "", "input_schema": {}}]
    history = [{"role": "user", "content": "write a poem about autumn"}]

    def run(system):
        req = AnthropicMessagesRequest(
            model="m",
            messages=[AnthropicMessage(role="user", content=history[0]["content"])],
            max_tokens=64,
            system=system,
        )
        return _inner_request(req, history, tools, True, defs=defs, used_output=0)

    assert run(None).system is None
    assert run("You are a helpful assistant.").system == "You are a helpful assistant."
    base = [{"type": "text", "text": "base"}]
    assert run(base).system == base


# ── the announce-retry guard (SPEC-51 follow-up, lead 12-18) ───────────────


def test_the_announce_guard_patterns_are_narrow():
    """With thinking off the no-steer model can announce a search and stop without calling the
    tool (the 12-15 failure class; the production deploy check reproduced it). The guard retries
    that round once with the tool forced — the patterns catch announce statements only: the
    observed announce texts fire, the clarifying asks and refusals that merely mention searching
    (also observed among the thinking-off misses) do not."""
    from yunshu_gateway.server_tools.runtime import announced_search

    # announces (observed in the thinking-off B run + the lead's production deploy check)
    assert announced_search("好的，我來為您搜尋台積電（TSMC）最近的重要新聞。")
    assert announced_search("好的，我來幫你查詢今日台北的天氣！")
    assert announced_search(
        "最新のPythonのバージョンを確認するために、公式情報や信頼できるソースを検索します。"
    )
    assert announced_search("Let me search for the latest release notes.")
    assert announced_search("I'll look up today's score for you.")
    # not announces: clarifying asks, refusals and offers that mention searching
    assert not announced_search(
        "I'd be happy to help you find information about ceasefire talks, "
        "but I need a bit more context."
    )
    assert not announced_search("很抱歉，我无法实时获取昨晚的最新体育比赛结果。")
    assert not announced_search("为了帮您查到准确的信息，您能否告诉我昨晚是几月几号？")
    assert not announced_search("I can't provide real-time sports scores or results.")
    assert not announced_search("write a poem about autumn")


def test_the_inner_request_force_overrides_the_round_choice():
    """The guard's retry re-runs a round with the tool forced: force wins over the later-round
    "auto" (and over the first-round fetch steer)."""
    from yunshu_gateway.server_tools.responses_loop import _inner_request
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    defs = _defs("web_search")
    tools = [
        {"name": "web_search", "description": "", "parameters": {"type": "object"}}
    ]
    req = ResponsesRequest(
        model="m",
        input=[{"type": "message", "role": "user", "content": "hi"}],
        tools=[{"type": "web_search"}],
    )
    hist = [{"type": "message", "role": "user", "content": "查詢今日台北天氣"}]
    out = _inner_request(req, hist, tools, False, defs=defs, force="web_search")
    assert out.tool_choice == {"type": "function", "name": "web_search"}
    out = _inner_request(req, hist, tools, False, defs=defs)
    assert out.tool_choice == "auto"


def test_the_sharp_wording_is_the_standard_description():
    """The F verdict shipped (lead 12-18 ruling, rsi/READY-S51.md §9): the sharper web_search
    description IS the standard wording on both surfaces — the usage rules that target the
    measured thinking-off miss classes (memory answers, refusals, clarifying asks) carry no
    flag; the measurement flags are deleted. The fetch steer is never gated."""
    from yunshu_gateway.server_tools import runtime

    desc_r = runtime.web_search_desc("responses")
    desc_a = runtime.web_search_desc("anthropic")
    # the usage rules target the measured thinking-off miss classes
    assert "knowledge cutoff" in desc_r and "knowledge cutoff" in desc_a
    assert "from memory" in desc_r and "from memory" in desc_a
    assert (
        "search first, then answer" in desc_r and "search first, then answer" in desc_a
    )
    # the plain measured wording is the base of both
    assert desc_r.startswith("Search with query, open_page with url")
    assert desc_a.startswith("Search the web for current information.")
    # the flags are gone: the registry no longer knows them
    from yunshu_engine import settings

    assert "YUNSHU_WEB_SEARCH_SHARP_DESC" not in settings.REGISTRY
    assert "YUNSHU_WEB_SEARCH_STEER" not in settings.REGISTRY

    # and the keyword steer stays deleted (the verdict's other half)
    defs = _defs("web_search")
    assert runtime.explicit_tool_request("查詢今日台北天氣", defs) is None
    # the fetch steer is never gated
    assert (
        runtime.explicit_tool_request(
            "fetch https://example.com/news", _defs("web_search", "web_fetch")
        )
        == "web_fetch"
    )
