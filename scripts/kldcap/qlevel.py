"""How much the quality gate captures: ``change`` (every engine merge) or ``release``.

A single decode path of the change level holds 1,500 to 4,600 tokens. That excludes a loss of 25 % KLD, not of 10 %: a change that perturbs every token
has a standard error of 6 to 9 % there. The release level scores about 6,000 to 20,000 decode tokens per path, for a standard error of about 3.4 %, so that
every single decode path is held to 10 % / 1 point (``qrule.MARGIN``).

``qplan`` is untouched on purpose: its source is the fingerprint of every change-level capture and of the reference, and both stay valid. The windows are
the same, so the reference (every position of every window) serves both levels.

* ``plain``: 704 forced steps per window instead of 128; ``apc``: all 28 windows, 352 steps; ``spec``: 20 windows.
* ``long`` / ``apclong`` / ``apcssd``: the 65K window is also cut at four shallower depths and decoded there. More steps at one depth would be more of the
  same text. Only the decode of these extra cuts is recorded: their prefill repeats positions the full window has."""

from __future__ import annotations

import string
from typing import Any

from . import qplan

LEVELS = ("change", "release")
STEPS = {
    "plain": 704,
    "apc": 352,
    "long": 1024,
    "apclong": 1024,
    "apcssd": 1024,
}
PER_DOMAIN: dict[str, int] = {}  # as at the other level: every window there is
LONG = ("long", "apclong", "apcssd")
DEPTHS = (0.86, 0.72, 0.58, 0.44)  # of a window of at least DEEP tokens
DEEP = 40_000


def extra_cuts(tok, rows: list[dict]) -> list[dict]:
    """The long windows again, ending earlier: ``long-1@b`` is a prefix of ``long-1`` (``qplan.ref_wid`` joins it to that window's reference)."""
    out = []
    for w in rows:
        if w["group"] != "long":
            continue
        ids = qplan.canonical(tok, w["text"])
        if len(ids) < DEEP:
            continue
        for letter, share in zip(string.ascii_lowercase[1:], DEPTHS, strict=False):
            end = qplan.stable_cut(tok, ids, int(len(ids) * share))
            out.append(
                {**w, "id": f"{w['id']}@{letter}", "text": tok.decode(ids[:end])}
            )
    return out


def build(tok, rows: list[dict], kind: str, level: str = "change") -> list[Any]:
    """``qplan.build`` at a level."""
    if level not in LEVELS:
        raise ValueError(f"no capture level {level!r}: {LEVELS}")
    if level == "change":
        return qplan.build(tok, rows, kind)
    steps, domains = dict(qplan.STEPS), dict(qplan.PER_DOMAIN)
    try:
        qplan.STEPS.update(STEPS)
        qplan.PER_DOMAIN.update(PER_DOMAIN)
        groups = qplan.build(
            tok, rows + (extra_cuts(tok, rows) if kind in LONG else []), kind
        )
    finally:
        qplan.STEPS.clear()
        qplan.STEPS.update(steps)
        qplan.PER_DOMAIN.clear()
        qplan.PER_DOMAIN.update(domains)
    for g in groups:
        for r in g.reqs:
            if "@" in r.wid:
                r.record_prefill = False
    return groups
