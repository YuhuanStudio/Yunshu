"""The default gate of a commit that declares itself lossless or a refactor: refactor equivalence (``refequiv``) first.

A candidate commit declares it with a subject starting ``refactor`` (optionally ``refactor(scope):``) or a ``Lossless: yes`` trailer line.
The dispatch trace of a decode round and a prefill span must be identical and the host time within noise; then the speed stages (paired
wall-clock pairs) are skipped, because equivalent dispatch traces cannot differ in speed beyond what the host time already bounds. A
trace that differs, or an unclear host time, runs the whole suite as given. ``--refactor`` forces the gate, ``--no-refequiv`` skips it.
"""

from __future__ import annotations

import re

SPEED_STAGES = ("speed", "speed_long", "speed_ttft_long", "gspec_speed", "conc")
_SUBJECT = re.compile(r"^refactor(\([^)]*\))?[:!]", re.I)
_TRAILER = re.compile(r"^lossless:\s*yes\s*$", re.I | re.M)


def declares_lossless(message: str) -> bool:
    subject = (message or "").strip().splitlines()[0] if (message or "").strip() else ""
    return bool(_SUBJECT.match(subject) or _TRAILER.search(message or ""))


def stages_after_gate(stages: list[str], results: list[dict]) -> tuple[list[str], str]:
    """The stages still to run after a passing refequiv (every mode PASS and no mode asked for speed pairs), and why."""
    if results and all(
        r["status"] == "PASS" and not r.get("speed_pairs") for r in results
    ):
        kept = [s for s in stages if s not in SPEED_STAGES]
        if len(kept) != len(stages):
            return (
                kept,
                "refequiv PASS (dispatch traces identical, host time within noise): speed stages skipped",
            )
        return kept, "refequiv PASS"
    return list(stages), "refequiv asks for the speed pairs: suite unchanged"
