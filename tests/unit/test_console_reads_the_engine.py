"""What the engine offers, the console reads, or somebody has said why not.

A new route, session fact or ``x_yunshu_*`` word with no decision turns this red; so does an entry here that the console
has since come to read, or that the engine no longer has. ``LEFT`` is not a to-do list with no end: an entry says either
why a page has no use for it, or what is still to be decided. Settings have their own test
(``test_console_settingdesc.py``).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from tests.support.routes import enumerate_routes

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "frontend" / "src"

LEFT_ROUTES = {
    "/debug/all": "every diagnostic at once; the pages read the single ones",
    "/debug/kernel-fallbacks": "for engine work, from a terminal",
    "/debug/models": "the Models page reads the management routes",
    "/debug/optimizations": "for engine work, from a terminal",
    "/debug/prometheus": "for a metrics collector, not a page",
    "/debug/weight-residency": "for engine work, from a terminal",
    "/v1/yunshu/bundle/manifest": "open: show what a support bundle holds before it is saved",
    "/v1/yunshu/cache/clear": "the Cache page clears by tier (/cache/tiers/clear)",
    "/v1/yunshu/leases/check": "asked by jobs outside the server before they start",
    "/v1/yunshu/leases/{}": "a lease is changed by the job that holds it; the page lists them",
    "/v1/yunshu/leases/{}/hold": "held and released by the job itself",
    "/v1/yunshu/models/cancel": "a download is stopped from its own row",
    "/v1/yunshu/models/impact": "open: the page works out what an unload frees by itself",
    "/v1/yunshu/models/register/{}": "removing a registration has no control yet",
    "/v1/yunshu/models/{}/tune/spec": "open: the speculation mode test has no control",
    "/v1/yunshu/qa/runs/{}/sessions": "the Verification page shows cells, not their sessions",
    "/v1/yunshu/session-secrets": "between the console process and the engine",
    "/v1/yunshu/session-secrets/revoke": "between the console process and the engine",
    "/v1/yunshu/spec-decode": "the page reads /debug/spec-decode, which has it per model",
}
# fields of an agent session's summary the page does not need to read
LEFT_SESSION_FACTS = {"created": "the list keeps the engine's order"}
LEFT_WORDS = {
    "x_yunshu_model": "open: the live settings name the model themselves (live-models.ts)",
    "x_yunshu_speech_model": "open: the live settings pick the speech model themselves",
    "x_yunshu_voices": "open: the live settings list voices of their own",
    "x_yunshu_duplex": "open: live talk chooses full duplex by it (feat/live-duplex-page)",
    "x_yunshu_notice": "open: what a live session says it cannot do",
    "x_yunshu_speak_threshold": "no control: the engine's own default",
    "x_yunshu_transcript_alignment": "open: where an interrupted reply was heard to",
}


def pages() -> list[str]:
    """The console's sources with the pieces of their addresses put together: constants, one-line path helpers, and
    every other ``${...}`` as ``{}``."""
    out = []
    for f in sorted(SRC.rglob("*.ts*")):
        if f.relative_to(SRC).parts[0] in ("i18n", "docs"):
            continue
        s = f.read_text()
        for name, value in re.findall(r'const (\w+) = "(/[^"]*)";', s):
            s = s.replace(f"${{{name}}}", value)
        for name, value in re.findall(r"const (\w+) = \([^()]*\) =>\s*`([^`]*)`", s):
            s = re.sub(rf"\$\{{{name}\([^{{}}]*?\)\}}", lambda _, v=value: v, s)
        out.append(re.sub(r"\$\{(?:[^{}`]|\{[^{}]*\})*\}", "{}", s))
    return out


def reads(sources: list[str], path: str) -> bool:
    segments = re.sub(r"^/v1(?=/)", "", path).strip("/").split("/")
    for s in sources:
        pattern = ""
        for part in segments:
            if part == "{}":
                pattern += r"/\{\}"
            elif re.search(rf"[\"']{re.escape(part)}[\"']", s):
                pattern += rf"/(?:{re.escape(part)}|\{{\}})"  # chosen by a variable
            else:
                pattern += "/" + re.escape(part)
        if re.search(pattern + r"(?![\w-])", s):
            return True
    return False


@pytest.fixture(scope="module")
def routes() -> set[str]:
    from yunshu_console.app import create_app as console
    from yunshu_gateway.main import create_app

    before = os.environ.get("YUNSHU_DEBUG_ROUTES")
    os.environ["YUNSHU_DEBUG_ROUTES"] = "1"
    try:
        served = enumerate_routes(create_app()) | enumerate_routes(
            console("http://127.0.0.1:1", poll=False)
        )
    finally:
        if before is None:
            os.environ.pop("YUNSHU_DEBUG_ROUTES", None)
        else:
            os.environ["YUNSHU_DEBUG_ROUTES"] = before
    paths = (r.split(" ", 1)[1] for r in served)
    return {
        re.sub(r"\{[^}]*\}", "{}", p)
        for p in paths
        if p.startswith(("/v1/yunshu", "/debug"))
    }


def decided(offered: set[str], read: set[str], left: dict[str, str]) -> None:
    undecided = sorted(offered - read - left.keys())
    assert not undecided, f"no page reads these and no reason is given: {undecided}"
    stale = sorted(k for k in left if k not in offered or k in read)
    assert not stale, f"remove from the list (read now, or gone): {stale}"
    assert all(left.values())


def test_every_route_is_read_or_left_out_for_a_reason(routes):
    sources = pages()
    decided(routes, {p for p in routes if reads(sources, p)}, LEFT_ROUTES)


def test_every_live_session_word_is_read_or_left_out_for_a_reason():
    words = {
        w
        for f in (ROOT / "python/yunshu_gateway").rglob("*.py")
        for w in re.findall(r"\bx_yunshu_[a-z_]+\b", f.read_text())
    }
    text = "\n".join(pages())
    decided(words, {w for w in words if re.search(rf"\b{w}\b", text)}, LEFT_WORDS)


def test_every_agent_session_fact_is_read_or_left_out_for_a_reason(tmp_path):
    from yunshu_console.agent.harness import SessionSpec
    from yunshu_console.agent.manager import Session

    spec = SessionSpec("x", tmp_path, "m", "http://127.0.0.1:1")
    facts = set(Session("s", spec).summary()) | {
        "approval_needs_secret",
        "approval_secret",
    }
    text = "".join((SRC / "agent" / n).read_text() for n in ("api.ts", "secret.ts"))
    decided(
        facts,
        {f for f in facts if re.search(rf"\b{f}\??:", text)},
        LEFT_SESSION_FACTS,
    )
