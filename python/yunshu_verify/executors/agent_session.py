"""``agent_session``: a scripted multi-turn tool-using conversation through the OpenAI chat API, judged fail closed.

The scenario comes from this repo's own ``scripts/research/covaudit_session.py`` (the Read-the-files scenario), in OpenAI tool format and shrunk: the user
asks for ``files`` files to be read one call per turn, each file (``file_tokens`` tokens) carries a needle, and the last
reply must name every needle. Each request echoes the model's own reply (its ``tool_calls``) and appends the tool result, as a
client does, so request k+1 extends request k exactly.

Per request: the tool call must parse (JSON arguments, the ``Read`` name, the expected path) and no tool markup may leak into the
text. After the last file, an idle gap (``gap_s``) and one more request must recall every needle. When the card claims a prefix
cache, each request after the first must report ``cached_tokens`` of at least 85 % of the previous prompt (``judge``); the first
prompt must exceed the 2048-token checkpoint grid, or the cache check cannot engage and the cell is INCONCLUSIVE.

The restart half of the covaudit scenario (SIGTERM, then a cold start with the SSD tier) needs a server of its own and is NOT
here: this cell only runs the idle gap, on the served session. A card that declares no tool support is N/A.

    [cell.agent_session_read]
    kind = "agent_session"
    files = 3
"""

from __future__ import annotations

import json
import random
import time
from typing import Any

from ..spec import Cell
from . import Ctx, Outcome, register
from . import _wire as w

GRID = 2048  # the hybrid checkpoints' prefix-snapshot grid (see identity.py)
CACHE_SHARE = 0.85
KNOBS = {
    "files": 3,
    "file_tokens": 1200,
    "gap_s": 30.0,
    "max_tokens": 256,
    "rules": 150,
}
WORDS = [
    "amber",
    "birch",
    "cedar",
    "delta",
    "ember",
    "frost",
    "glint",
    "hazel",
    "ivory",
    "jade",
    "kelp",
    "lotus",
    "maple",
    "nectar",
    "onyx",
    "pearl",
    "quartz",
    "raven",
    "sage",
    "tulip",
    "umber",
    "violet",
    "willow",
    "xenon",
]
TOOL = {
    "type": "function",
    "function": {
        "name": "Read",
        "description": "Read a file from the working tree.",
        "parameters": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
        },
    },
}


def needle(i: int) -> str:
    return f"{WORDS[i % len(WORDS)].upper()}-{(i * 7919) % 9000 + 1000}"


def path_of(i: int) -> str:
    return f"src/pkg/mod_{i}.py"


def file_text(i: int, tokens: int) -> str:
    """A deterministic module of about ``tokens`` tokens (3 characters per token) with the needle on its first line."""
    rng = random.Random(1000 + i)
    lines = [f'SECRET_CODE = "{needle(i)}"  # module {i}']
    n = 0
    while n < tokens * 3:
        a, b = rng.randrange(100), rng.choice(WORDS)
        ln = f"def {b}_{rng.randrange(10**6)}(x, y):\n    return (x * {a}) + y  # {b} {a}"
        lines.append(ln)
        n += len(ln) + 1
    return "\n".join(lines)


def system_prompt(rules: int) -> str:
    return (
        "You are a coding agent working in a repository through tools. Read files with Read. Be concise.\n"
        + "".join(
            f"Rule {i}: keep changes minimal, keep the existing style, never invent file contents.\n"
            for i in range(1, rules + 1)
        )
    )


def _is_object_json(call: dict) -> bool:
    """Every tool call's arguments must parse as a JSON object (a call that does not parse is never a pass)."""
    try:
        return isinstance(
            json.loads((call.get("function") or {}).get("arguments") or "{}"), dict
        )
    except ValueError:
        return False


def validate(cell: Cell) -> None:
    for k in KNOBS:
        if k in cell.params and not isinstance(cell.params[k], (int, float)):
            raise ValueError(f"{k} must be a number")
    if int(cell.params.get("files", 3)) < 1:
        raise ValueError("files must be at least 1")


def judge(
    turns: list[dict], files: int, claims_cache: bool, gap_s: float
) -> tuple[str, list[str], dict]:
    """(status, reasons, evidence) of one session. Each turn: ``tool_ok`` (a valid Read for file k, or None for the last),
    ``tool_markup``, ``text``, ``prompt_tokens``, ``cached``, ``k`` (1..files+1), ``gap_before``."""
    bad: list[str] = []
    for t in turns:
        tag = f"turn {t['k']}"
        if t.get("unparsed"):
            bad.append(
                f"{tag}: {t['unparsed']} tool call(s) whose arguments are not a JSON object"
            )
        if t["tool_markup"]:
            bad.append(f"{tag}: tool markup leaked into the text")
        if t["k"] <= files and not t["tool_ok"]:
            bad.append(
                f"{tag}: no valid Read call for {path_of(t['k'])} (arguments must parse and name the file)"
            )
        if t["k"] == files + 1:
            miss = [
                needle(i) for i in range(1, files + 1) if needle(i) not in t["text"]
            ]
            if miss:
                bad.append(
                    f"{tag}: the final reply lacks the needles {miss}: {t['text'][:120]!r}"
                )
    if bad:
        return "FAIL", bad, {}
    first = turns[0]["prompt_tokens"]
    ev = {
        "prompt_tokens": [t["prompt_tokens"] for t in turns],
        "cached": [t["cached"] for t in turns],
        "gap_s": gap_s,
    }
    if not claims_cache:
        ev["cache"] = "not claimed by the card: cached_tokens not judged"
        return "PASS", [], ev
    if first < GRID:
        return (
            "INCONCLUSIVE",
            [
                f"turn 1 prompt is {first} tokens, under the {GRID}-token grid: the cache check cannot engage"
            ],
            ev,
        )
    for prev, t in zip(turns, turns[1:], strict=False):
        want = int(CACHE_SHARE * prev["prompt_tokens"])
        if t["cached"] < want:
            bad.append(
                f"turn {t['k']}: cached {t['cached']} < {want} (85% of turn {prev['k']}'s {prev['prompt_tokens']}-token prompt)"
            )
    if bad:
        return "FAIL", bad, ev
    return "PASS", [], ev


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    k = {**KNOBS, **{x: cell.params[x] for x in KNOBS if x in cell.params}}
    card = w.card(ctx)
    if not ((card.get("yunshu") or {}).get("tools") or {}).get("supported"):
        return Outcome("N/A", ["card declares no tool support"])
    claims = bool(
        ((card.get("yunshu") or {}).get("prefix_cache") or {}).get("supported")
    )
    files = int(k["files"])
    extra = w.thinking_off(card)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(int(k["rules"]))},
        {
            "role": "user",
            "content": f"Read the files {path_of(1)} through {path_of(files)} with the Read tool, one call per turn "
            "and nothing else. After the last file reply with one line `CODES: ` followed by the SECRET_CODE of each file in order, "
            "separated by spaces.",
        },
    ]
    turns: list[dict] = []
    for step in range(1, files + 2):
        last = step == files + 1
        if last and float(k["gap_s"]) > 0:
            time.sleep(float(k["gap_s"]))  # the idle gap: the cache must survive it
        g = w.chat(
            ctx,
            {
                "messages": messages,
                "max_tokens": int(k["max_tokens"]),
                "tools": [TOOL],
                "tool_choice": "auto",
                **extra,
            },
        )
        rec = {
            "k": step,
            "tool_markup": "<tool_call>" in g.content or "<function=" in g.content,
            "text": g.content,
            "prompt_tokens": int(g.usage.get("prompt_tokens") or 0),
            "cached": g.cached,
            "tool_ok": None,
            "unparsed": sum(1 for c in g.tool_calls if not _is_object_json(c)),
        }
        turns.append(rec)
        if last:
            break
        call = next(
            (c for c in g.tool_calls if c.get("function", {}).get("name") == "Read"),
            None,
        )
        args = None
        if call is not None:
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except ValueError:
                args = None
        rec["tool_ok"] = bool(
            isinstance(args, dict) and path_of(step) in str(args.get("file_path"))
        )
        tid = (call or {}).get("id") or f"call_{step}"
        messages = messages + [
            {
                "role": "assistant",
                "content": g.content or None,
                "tool_calls": [
                    {
                        "id": tid,
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "arguments": json.dumps(args or {}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": tid,
                "content": file_text(step, int(k["file_tokens"])),
            },
        ]
        if not rec["tool_ok"]:
            break  # the session cannot continue without its call; the judge names it
    status, reasons, evidence = judge(turns, files, claims, float(k["gap_s"]))
    evidence["restart_half"] = (
        "not run here: the SIGTERM and cold-start half needs a server of its own (covaudit_session.py restart)"
    )
    if status == "PASS":
        return Outcome(evidence=evidence, status="PASS")
    if status == "INCONCLUSIVE":
        return Outcome("INCONCLUSIVE", reasons, evidence=evidence)
    return Outcome("FAIL", reasons, evidence=evidence)


register("agent_session", run, validate)
