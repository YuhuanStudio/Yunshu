"""``yunshu.answer_match``: a namespaced /v1/evals grader (x-yunshu extension, not in the OpenAI spec).

The OpenAI graders compare whole strings or ask a judge model. Accuracy benchmarks need the answer pulled
out of a free-form reply first, so this grader extracts, then compares:

* ``choice_letter``: the answer letter of a multiple-choice reply (``letters`` = the valid ones, default ``ABCD``),
  against ``reference`` (the right letter).
* ``last_number``: the last number of the reply against the last integer in ``reference`` (GSM8K style).
* ``contains_any``: the reply contains any of ``references`` (a list, or a JSON list string), case-insensitively.
* ``python_tests``: the reply's Python code runs against ``tests`` (source defining ``check(candidate)``), in the
  code sandbox with its time / memory / network limits, never in this process. ``entry_point`` names the
  function; ``prompt`` (the task's signature + docstring) completes a reply that is only a function body.

Fields ``input`` (the reply), ``reference`` / ``references`` / ``tests`` / ``prompt`` are templates like every
other grader. The grade is 1.0 or 0.0.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from decimal import Decimal
from threading import Event
from typing import cast

from .conversations_store import ConversationError
from .evals_grading import render
from .security import outward

EXTRACTS = ("choice_letter", "last_number", "contains_any", "python_tests")
_PY_TIMEOUT_S = 20.0


def choice_letter(response: str, letters: str = "ABCD") -> str:
    """The answer letter: ``answer is X`` / ``answer: X`` last, else the last standalone letter, else a
    leading letter; empty when the reply names none. The article "a" is not option A: a lower-case "a" counts
    only as the reply's first word or inside parentheses, so "it's C because a ..." is C (the CLI scorer this
    replaced read it as A)."""
    upper = response.strip().upper()
    pattern = re.escape(letters)
    matches: list[str] = re.findall(
        r"(?:answer\s*(?:is|:)\s*)([" + pattern + r"])\b", upper
    )
    if matches:
        return matches[-1]
    text = response.strip()
    loose = [
        m.group(1).upper()
        for m in re.finditer(r"\b([" + pattern + pattern.lower() + r"])\b", text)
        if m.group(1) != "a" or m.start() == 0 or text[max(0, m.start() - 1)] == "("
    ]
    if loose:
        return loose[-1]
    head = text[:1].upper()
    return head if head and head in letters else ""


def _canonical_number(raw: str) -> str:
    """``1,234`` -> ``1234``, ``18.0`` -> ``18``, ``$18.50`` -> ``18.5``: the value, not the digits."""
    value = Decimal(raw.replace(",", ""))
    text = format(value.normalize(), "f")
    return "0" if text in ("-0", "") else text


def _numbers(text: str) -> list[str]:
    return [
        _canonical_number(m)
        for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        if re.search(r"\d", m)
    ]


def last_number(response: str) -> str:
    numbers = _numbers(response)
    return numbers[-1] if numbers else ""


def _as_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return [str(value)]
    return [str(v) for v in parsed] if isinstance(parsed, list) else [str(parsed)]


def code_of(response: str) -> str:
    """The last fenced code block of the reply (indentation kept), else its non-comment lines."""
    blocks: list[str] = re.findall(r"```(?:python)?\s*\n(.*?)```", response, re.DOTALL)
    if blocks:
        return (
            blocks[-1].strip("\n").rstrip()
        )  # leading indent matters: a body-only reply
    lines = [
        ln
        for ln in response.strip().split("\n")
        if ln.strip() and not ln.strip().startswith("#")
    ]
    return "\n".join(lines)


def program(code: str, prompt: str, tests: str, entry_point: str) -> str:
    """The script the sandbox runs: the candidate (completed by the prompt when it is only a body), the tests, the call."""
    if re.search(rf"^def\s+{re.escape(entry_point)}\b", code, re.MULTILINE):
        imports = [
            ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))
        ]
        source = "\n".join(imports) + "\n" + code
    else:
        source = prompt + code
    return f"{source}\n\n{tests}\n\ncheck({entry_point})\n"


def with_pass_marker(source: str, marker: str) -> str:
    """The program ends by printing ``marker``: a reply that exits early (``sys.exit(0)``) never reaches it."""
    return f"{source}print({marker!r})\n"


class GraderInfraError(RuntimeError):
    """The sandbox could not run the program (not a wrong answer): the item is an error, not a 0."""


async def run_python(source: str, event: Event | None = None) -> bool:
    """Run ``source`` in a throw-away sandbox container; True when it exits 0 and reaches its pass marker.
    A cancelled run (``event``) stops the sandbox execution."""
    from .sandbox import files as cfiles
    from .sandbox.executor import get_executor

    executor = get_executor()
    manager = executor.manager
    marker = "yunshu-pass-" + uuid.uuid4().hex
    container = manager.create(prefix="container", ttl_s=300)
    try:
        cfiles.write_file(
            container, "main.py", with_pass_marker(source, marker).encode()
        )
        task = asyncio.ensure_future(
            executor.bash(container, "python3 main.py", timeout=_PY_TIMEOUT_S)
        )
        while not task.done():
            if event is not None and event.is_set():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise GraderInfraError("run cancelled")
            await asyncio.wait({task}, timeout=0.2)
        result = task.result()
    finally:
        manager.delete(container.id)
    if not result.ok and result.error_code == "unavailable":
        raise GraderInfraError(f"the sandbox could not run the program: {result.text}")
    return bool(
        result.ok and result.return_code == 0 and marker in (result.stdout or "")
    )


async def answer_match(
    criterion: dict, context: dict, event: Event | None = None
) -> dict:
    g = render(criterion, context)
    extract = g.get("extract")
    reply = g["input"]
    if extract == "choice_letter":
        passed = (
            choice_letter(reply, g.get("letters", "ABCD"))
            == str(g["reference"]).upper()
        )
    elif extract == "last_number":
        expected = _numbers(str(g["reference"]))
        passed = bool(expected) and last_number(reply) == expected[-1]
    elif extract == "contains_any":
        text = reply.lower().strip()
        passed = any(
            r.lower().strip() in text for r in _as_list(g["references"]) if r.strip()
        )
    elif extract == "python_tests":
        if not outward.outward_allowed():
            raise ConversationError(403, outward.REFUSED, "lan_tools_disabled")
        passed = await run_python(
            program(code_of(reply), g.get("prompt", ""), g["tests"], g["entry_point"]),
            event,
        )
    else:
        raise ConversationError(400, f"Unknown extract {extract!r}", "invalid_value")
    return dict(name=g["name"], type=g["type"], score=float(passed), passed=passed)


def validate(g: dict, invalid) -> None:
    """Request-time shape check (``invalid`` raises the router's 400)."""
    extract = g.get("extract")
    if extract not in EXTRACTS:
        invalid(f"yunshu.answer_match extract must be one of {', '.join(EXTRACTS)}")
    if not isinstance(g.get("input"), str):
        invalid("yunshu.answer_match requires a string input")
    if extract == "python_tests" and not outward.outward_allowed():
        raise ConversationError(403, outward.REFUSED, "lan_tools_disabled")
    need = {
        "choice_letter": ("reference",),
        "last_number": ("reference",),
        "contains_any": ("references",),
        "python_tests": ("tests", "entry_point"),
    }[cast(str, extract)]
    for key in need:
        if not isinstance(g.get(key), str):
            invalid(f"yunshu.answer_match {extract} requires a string {key}")
    if "letters" in g and not (
        isinstance(g["letters"], str) and g["letters"].isalpha()
    ):
        invalid("yunshu.answer_match letters must be a string of letters")
