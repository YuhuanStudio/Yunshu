"""Accepted refequiv trace changes: a change that is meant to alter the dispatch trace (a kernel fused or replaced) is recorded
once, keyed by the base / candidate commits, the checkpoint and the mode, with the kernels that may differ and the reason.

``apply`` turns a FAIL into ACCEPTED only when ALL of these hold: the pair, model and mode are listed; the host time is not slower
(``same`` or ``faster``); every kernel that differs (in either trace) matches the entry's ``kernels`` regex; the dispatch counts
are equal when the entry says so. Anything else stays FAIL: an entry cannot excuse a different change in the same pair.
Entries live in ``refequiv_accepted.toml`` next to the package (see the header there).
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

DEFAULT = Path(__file__).resolve().parent.parent / "refequiv_accepted.toml"
# keys the result store adds next to the kernel names
_META = {"device", "execution_device", "remote_host"}


def load(path: Path = DEFAULT) -> list[dict]:
    return list(tomllib.loads(path.read_text(encoding="utf-8")).get("accepted", []))


def sha_of(tree: str) -> str | None:
    """The commit a tree directory is at (None: not a git checkout)."""
    r = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return r.stdout.strip() or None if r.returncode == 0 else None


def _differing_kernels(res: dict) -> set[str]:
    names: set[str] = set()
    for t in res.get("dispatch_trace", {}).values():
        if isinstance(t, dict) and not t.get("equal", True):
            for side in ("only_base", "only_cand"):
                names |= {k for k in (t.get(side) or {}) if k not in _META}
    return names


def apply(res: dict, entries: list[dict] | None = None, resolve=sha_of) -> dict:
    """``res`` (one mode's result with mode / model / base_tree / cand_tree): FAIL -> ACCEPTED with the entry's reason when an entry covers it."""
    if res.get("status") != "FAIL":
        return res
    entries = load() if entries is None else entries
    if not entries:
        return res
    base, cand = resolve(res["base_tree"]) or "", resolve(res["cand_tree"]) or ""
    host = res.get("host_us_per_round", {}).get("verdict")
    kernels = _differing_kernels(res)
    traces = res.get("dispatch_trace", {}).values()
    for e in entries:
        if not (base.startswith(e["base"]) and cand.startswith(e["cand"])):
            continue
        if (
            e["model"].lower() not in str(res.get("model", "")).lower()
            or res.get("mode") not in e["modes"]
        ):
            continue
        if host not in ("same", "faster") or not kernels:
            continue
        if not all(re.search(e["kernels"], k) for k in kernels):
            continue
        if e.get("counts_equal", True) and any(
            isinstance(t, dict) and t.get("count_base") != t.get("count_cand")
            for t in traces
        ):
            continue
        res["status"] = "ACCEPTED"
        res["accepted_reason"] = e["reason"]
        return res
    return res


def describe(res: dict) -> str:
    return (
        f"accepted trace change: {res['accepted_reason']}"
        if res.get("status") == "ACCEPTED"
        else ""
    )


__all__: list[Any] = ["apply", "load", "sha_of", "describe"]
