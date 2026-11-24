"""Merge-train gating: N READY branches become ONE integration head and ONE gate set, instead of N full gates.

``build`` merges the branches (in the order given) onto the base in a detached worktree; a branch that does not merge cleanly is left out and
named. ``gate_models`` is the union of what the merged diff can affect (``impact``), restricted to the standard gate models: a train of
verify-tool / docs / gateway branches loads no big model at all. ``culprit`` finds the first branch whose prefix of the train fails the
gate (the train is bisected by rebuilding prefixes, so a failure costs a handful of extra gates instead of re-gating every branch).
"""

from __future__ import annotations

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
    "qwen2.5-7b-instruct-4bit",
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
