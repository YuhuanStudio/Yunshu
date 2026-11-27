"""Engagement gate of a perf A/B: a speed number of a path the candidate never ran is not a measurement.

VERIFY-ROWS burned a 35-minute M5 A/B where both arms ran MTP and the change was DFlash-only: the verdict was INCONCLUSIVE after the
GPU minutes. A suite with a timing stage must now say which candidate path it measures, and ``smoke`` (the first stage, a few minutes)
checks it on the candidate's server log before any pair runs:

* ``--engaged log:REGEX | spec:MODE`` (repeatable), or
* nothing given: the changed files name the feature (``derive``: a ``dflash`` / ``mtp`` / ``ngram`` / ``draftlm`` file of
  ``python/yunshu_engine`` means ``spec:<that mode>``), only when exactly one mode is named; or
* ``--engaged-na REASON``: the change is not behind an engaged path (a kernel on every path, a scheduler); recorded in the run.

No flag, nothing derivable and no reason: refused before anything is queued (``problems``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

# stages whose numbers are timings (a speed claim about the candidate's path)
PERF_STAGES = (
    "speed",
    "speed_long",
    "speed_ttft_long",
    "gspec_speed",
    "conc",
    "round_profile",
)
_FILE_MODES = (
    ("dflash", "dflash"),
    ("mtp", "mtp"),
    ("ngram", "ngram"),
    ("draftlm", "draftlm"),
)


def perf_stages(stages: Iterable[str]) -> list[str]:
    return [s for s in stages if s in PERF_STAGES]


def derive(paths: Sequence[str] | None) -> list[str]:
    """``spec:MODE`` when the changed engine files name exactly one speculative mode, else []. A change that touches several modes
    (or none) names no single path: the caller must say which one it measures."""
    modes = set()
    for p in paths or ():
        if not p.startswith("python/yunshu_engine/"):
            continue
        name = p.rsplit("/", 1)[-1].lower()
        for needle, mode in _FILE_MODES:
            if needle in name:
                modes.add(mode)
    return [f"spec:{m}" for m in sorted(modes)] if len(modes) == 1 else []


def problems(
    perf: Sequence[str],
    engaged: Sequence[str],
    na_reason: str | None,
    derived: Sequence[str],
) -> list[str]:
    """Why a perf suite is refused before it is queued (empty: it names its path, or says there is none)."""
    if not perf or engaged or derived or (na_reason or "").strip():
        return []
    return [
        f"feature not engaged check missing: the timing stage(s) {list(perf)} measure the candidate's path, but no engagement was given "
        "and the changed files name no single speculative mode: pass --engaged log:REGEX | spec:MODE (checked on the candidate's server "
        "log by `smoke`, before any pair runs), or --engaged-na REASON when the change is not behind an engaged path"
    ]
