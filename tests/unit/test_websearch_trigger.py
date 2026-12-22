"""SPEC-51: when the model searches the web — the deterministic parts.

The model-level numbers (recall on need-search, false-search rate, refusals per variant, on
Qwen4-35B-A3B-oQ4e-mtp) live in rsi/READY-S51.md and the commit message, not here: they need a
served model and are not deterministic. What is tested here is the machinery those numbers stand
on — the labelled trigger set as committed data, and the deterministic prompt assembly after the
ship decision (lead 12-18 mode split) and the SPEC-63 alignment (lead 12-19): every
server-invented forcing is gone — the search keyword steer, the "fetch <url>" steer, the
announce-retry guard and the web-call budget — the client's tool_choice is the only forcing
(rsi/STUDY-63.md §7), no surface injects a date/usage note.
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


def test_every_server_invented_forcing_is_gone():
    """SPEC-51 deleted the keyword steer (lead 12-18 F ruling); SPEC-63 (lead 12-19) deletes the
    rest: the "fetch <url>" steer, the announce-retry guard and the web-call budget — no
    reference engine forces a search (rsi/STUDY-63.md §7), the client's tool_choice is the only
    forcing. The deleted machinery stays deleted."""
    from yunshu_engine import settings
    from yunshu_gateway.server_tools import runtime

    # SPEC-63 deletions (lead 12-19 rulings 1-2)
    assert not hasattr(runtime, "explicit_tool_request")
    assert not hasattr(runtime, "_FETCH_ASK")
    assert not hasattr(runtime, "announced_search")
    assert not hasattr(runtime, "_ANNOUNCED_SEARCH")
    assert "YUNSHU_SERVER_TOOL_WEB_CALL_BUDGET" not in settings.REGISTRY
    # the SPEC-51 deletion stays deleted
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

    req = _responses_req()
    tools = [
        {"type": "function", "name": "web_search", "description": "", "parameters": {}}
    ]

    out = _inner_request(req, [], tools, True)
    assert _first_input(out)["role"] == "user"

    # a fetch-style declaration is unchanged too
    fetch_tools = [
        {"type": "function", "name": "web_fetch", "description": "", "parameters": {}}
    ]
    out = _inner_request(req, [], fetch_tools, True)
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


# ── no server-invented forcing (SPEC-63, lead 12-19) ───────────────────────


def test_the_inner_request_never_invents_a_forcing():
    """SPEC-63 (lead 12-19, ruling 1): the round's tool_choice is the client's — a first round
    with no tool_choice keeps no tool_choice even when the user text names a URL to fetch (the
    fetch steer is deleted), and later rounds are "auto" (no force parameter exists)."""
    from yunshu_gateway.server_tools.responses_loop import _inner_request
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    tools = [
        {"name": "web_search", "description": "", "parameters": {"type": "object"}}
    ]
    req = ResponsesRequest(
        model="m",
        input=[{"type": "message", "role": "user", "content": "hi"}],
        tools=[{"type": "web_search"}],
    )
    hist = [
        {"type": "message", "role": "user", "content": "fetch https://example.com/news"}
    ]
    out = _inner_request(req, hist, tools, True, used_output=0)
    assert out.tool_choice is None  # the client's choice stands; no fetch steer
    out = _inner_request(req, hist, tools, False, used_output=0)
    assert out.tool_choice == "auto"


def test_the_sharp_wording_is_the_standard_description():
    """The F verdict shipped (lead 12-18 ruling, rsi/READY-S51.md §9): the sharper web_search
    description IS the standard wording on both surfaces — the usage rules that target the
    measured thinking-off miss classes (memory answers, refusals, clarifying asks) carry no
    flag; the measurement flags are deleted. (SPEC-63 arms this wording against the reference
    style on the 139 rows; the measurement clause decides what ships.)"""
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
