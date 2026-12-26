"""Merge-train gating: N READY branches become ONE integration head and ONE gate set, instead of N full gates.

``build`` merges the branches (in the order given) onto the base in a detached worktree; a branch that does not merge cleanly is left out and
named. ``gate_models`` is the union of what the merged diff can affect (``impact``), restricted to the standard gate models: a train of
verify-tool / docs / gateway branches loads no big model at all. ``culprit`` finds the first branch whose prefix of the train fails the
gate (the train is bisected by rebuilding prefixes, so a failure costs a handful of extra gates instead of re-gating every branch).
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import impact

# the models a refactor-gate normally runs on (one resident worker of each is the cost of a gate)
GATE_MODELS = (
    "qwen3.8-27b-oq4e-mtp",
    "qwen3.8-flash-next-oq2.5e-mtp",
    "gemma-4-e4b-it-bf16",
    "llama-3.1-8b-instruct-4bit",
)


def _git(
    repo: Path | str, *args: str, check: bool = True
) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(
            f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()[:300]}"
        )
    return r


@dataclass
class Train:
    head: str
    path: Path
    merged: list[str] = field(default_factory=list)
    conflicted: list[str] = field(default_factory=list)


def build(repo: Path | str, base: str, branches: list[str], path: Path) -> Train:
    """A detached worktree at ``path`` holding ``base`` with every cleanly mergeable branch merged in order."""
    _git(repo, "worktree", "add", "-q", "--detach", str(path), base)
    t = Train(head=_git(path, "rev-parse", "HEAD").stdout.strip(), path=path)
    for b in branches:
        r = _git(
            path, "merge", "--no-ff", "-q", "-m", f"train: merge {b}", b, check=False
        )
        if r.returncode:
            _git(path, "merge", "--abort", check=False)
            t.conflicted.append(b)
        else:
            t.merged.append(b)
    t.head = _git(path, "rev-parse", "HEAD").stdout.strip()
    return t


def changed(repo: Path | str, base: str, head: str) -> list[str] | None:
    r = _git(repo, "diff", "--name-only", base, head, check=False)
    return r.stdout.split() if r.returncode == 0 else None


def gate_models(
    names: list[str] | None, models: tuple[str, ...] = GATE_MODELS
) -> tuple[list[str], impact.Impact]:
    """(the gate models this union of changes can affect, the impact it came from)."""
    imp = impact.classify(names)
    return [m for m in models if imp.affects(m)], imp


def culprit(branches: list[str], passes: Callable[[list[str]], bool]) -> str | None:
    """The first branch whose prefix fails ``passes`` (a gate run on the train of that prefix), assuming a failure persists once a branch that
    causes it is in. None when the whole train passes. Costs ceil(log2 N) + 1 gate runs."""
    if passes(branches):
        return None
    lo, hi = (
        0,
        len(branches),
    )  # passes(branches[:lo]) is true (the empty train), passes(branches[:hi]) is false
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if passes(branches[:mid]):
            lo = mid
        else:
            hi = mid
    return branches[hi - 1]


# ---- the M3 suite lane --------------------------------------------------------------------------------------------
# One full unit-suite run on the helper Mac for the whole stack (instead of one per branch behind the single m3run lock).
# Verdicts fail closed: PASS needs m3run's "RESULT exit=0 (PASS" plus a pytest summary with passed tests and no failed /
# error / skip-budget line; a summary with failures is FAIL (blames a branch); anything else (ssh drop, stall kill, no
# summary) is INFRA: retried once, never blamed on a branch.


class Suite:
    PASS, FAIL, INFRA = "PASS", "FAIL", "INFRA"


_SUMMARY = re.compile(r"^=* ?(?:\d+ \w+(?:, )?)+.* in [\d.]+s", re.M)
_BAD = re.compile(r"\b[1-9]\d* (?:failed|errors?)\b|SKIP BUDGET EXCEEDED", re.I)
_PASSED = re.compile(r"\b[1-9]\d* passed\b")


class Rerun:
    MARK = "TRAIN-RERUN-OF-FAILED"


_FAILED_LINE = re.compile(r"^FAILED (\S+)", re.M)


def flaky_tests(out: str) -> list[str]:
    """Tests that failed in the full run but passed in the in-session ``--lf`` rerun (empty without a rerun)."""
    if Rerun.MARK not in out:
        return []
    first, _, second = out.partition(Rerun.MARK)
    return sorted(set(_FAILED_LINE.findall(first)) - set(_FAILED_LINE.findall(second)))


def classify(rc: int, out: str) -> str:
    """PASS / FAIL / INFRA of one m3run session from its exit code and output. When the session reran its failed tests
    (``Rerun.MARK``) the verdict is the rerun's: a failure that does not reproduce is a flake, not a blamed branch. The
    skip-budget line is printed before the closing lines, so the patterns look at the whole judged text, not a tail."""
    judged = out.partition(Rerun.MARK)[2] if Rerun.MARK in out else out
    has_summary = bool(_SUMMARY.search(out[-20000:]))
    if (
        rc == 0
        and "m3run: RESULT exit=0 (PASS" in out[-20000:]
        and has_summary
        and _PASSED.search(judged)
        and not _BAD.search(judged)
    ):
        return Suite.PASS
    if has_summary and _BAD.search(judged):
        return Suite.FAIL
    return Suite.INFRA


class InfraError(RuntimeError):
    """The helper gave no evidence twice in a row: the train stops instead of blaming a branch."""


@dataclass
class M3Report:
    passed: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(
        default_factory=dict
    )  # branch -> why it is not in the PASS stack
    runs: int = 0


def m3_train(
    branches: list[str],
    build_stack: Callable[[list[str]], tuple[list[str], dict[str, str]]],
    run_suite: Callable[[list[str]], str],
) -> M3Report:
    """``build_stack(bs)`` -> (cleanly merged branches in order, {conflicting branch: reason}); ``run_suite(stack)`` -> a
    ``classify`` verdict of that exact stack. Runs the whole stack once; on FAIL finds the first breaking branch with
    ``culprit`` (binary search over prefixes), drops it and re-runs the rest. A stack that passes is the merge order for
    the lead. Pure of git and ssh, so the logic is unit tested."""
    rep = M3Report()
    stack, conflicts = build_stack(list(branches))
    rep.dropped.update(conflicts)

    seen: dict[tuple[str, ...], str] = {}

    def verdict(s: list[str]) -> str:
        if (
            tuple(s) in seen
        ):  # a failing stack is never run twice (m3run caches only PASS)
            return seen[tuple(s)]
        for _ in range(2):
            rep.runs += 1
            v = run_suite(s)
            if v != Suite.INFRA:
                seen[tuple(s)] = v
                return v
        raise InfraError(f"no evidence twice for a stack of {len(s)} branches")

    while stack:
        if verdict(stack) == Suite.PASS:
            rep.passed = list(stack)
            return rep
        bad = culprit(stack, lambda prefix: verdict(prefix) == Suite.PASS)
        assert bad is not None
        rep.dropped[bad] = "first branch whose inclusion fails the full M3 suite"
        stack, conflicts = build_stack([b for b in stack if b != bad])
        rep.dropped.update(conflicts)
    return rep


def m3_suite(wt: Path, out_file: Path) -> str:
    """The full unit suite of the worktree's HEAD on the helper; its output goes to ``out_file``. A run with failures
    reruns just those tests once in the same session (``--lf``), so one flaky test does not cost a bisect."""
    lf = ".pytest_cache/v/cache/lastfailed"
    script = (
        "python -m pytest -q -n 12 --dist worksteal tests/unit; rc=$?; "
        f"if [ $rc -eq 1 ] && [ -s {lf} ] && [ \"$(cat {lf})\" != '{{}}' ]; "
        f"then echo {Rerun.MARK}; python -m pytest -q --lf tests/unit; rc=$?; fi; exit $rc"
    )
    cmd = [str(wt / "scripts/dev/m3run"), "--committed", "--", "bash", "-c", script]
    with out_file.open("w") as f:
        p = subprocess.run(cmd, cwd=wt, stdout=f, stderr=subprocess.STDOUT, text=True)
    return classify(p.returncode, out_file.read_text(errors="replace"))


def restack(
    wt: Path, base: str, branches: list[str]
) -> tuple[list[str], dict[str, str]]:
    """Reset the train worktree ``wt`` to ``base`` and merge ``branches`` in order; a conflicting branch is aborted and
    reported. Returns (merged, {conflicting: reason})."""
    _git(wt, "checkout", "-q", "--detach", base)
    merged, conflicts = [], {}
    for b in branches:
        r = _git(
            wt, "merge", "--no-ff", "-q", "-m", f"train: merge {b}", b, check=False
        )
        if r.returncode:
            _git(wt, "merge", "--abort", check=False)
            conflicts[b] = "does not merge cleanly onto the stack"
        else:
            merged.append(b)
    return merged, conflicts
