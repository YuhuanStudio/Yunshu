"""Pure helpers of fn_split_bisect.py: which op row a module or cache state belongs to, and the pass/fail summary.

The rows follow docs/research/modv2/PREFIX_EXACTNESS.md (Flash-Next split-invariant prefill): GDN (linear_attn and its
recurrent / conv state), QSA (self_attn and its KV / indexer state), MoE (mlp), hyper connections, PLE. No MLX here.
"""

from __future__ import annotations

import re

OPS = ("control", "gdn", "qsa", "moe", "hyper_connection", "ple", "other")

_MODULE = (
    (re.compile(r"\.linear_attn$"), "gdn"),
    (re.compile(r"\.self_attn$"), "qsa"),
    (re.compile(r"\.mlp$"), "moe"),
    (re.compile(r"hyper_connection$"), "hyper_connection"),
    (re.compile(r"\.ple$"), "ple"),
)
_STATE = (
    (re.compile(r"ArraysCache"), "gdn"),  # the recurrent and conv state of a GDN layer
    (re.compile(r"KVCache|QSA|Indexer", re.I), "qsa"),
)


def op_of(name: str) -> str:
    """The op row of a recorded module ("L3.linear_attn") or cache state ("cache5.ArraysCache.state0")."""
    if name.startswith("control."):
        return "control"  # the cold run repeated: any difference is run-to-run noise, not a cut effect
    for pattern, op in _MODULE + _STATE:
        if pattern.search(name):
            return op
    return "other"


def by_op(worst: dict[str, float]) -> dict[str, dict]:
    """Per op row: the worst max |difference| over its members and the members that differ."""
    out = {op: {"max_abs_diff": 0.0, "differs": [], "members": 0} for op in OPS}
    for name, diff in worst.items():
        row = out[op_of(name)]
        row["members"] += 1
        row["max_abs_diff"] = max(row["max_abs_diff"], float(diff))
        if diff > 0:
            row["differs"].append(name)
    return {op: row for op, row in out.items() if row["members"]}


def passed(summary: dict[str, dict]) -> bool:
    """Every op row bit-equal under every split."""
    return all(row["max_abs_diff"] == 0 for row in summary.values())


def report(summary: dict[str, dict]) -> list[str]:
    lines = []
    for op, row in summary.items():
        verdict = (
            "bit-equal"
            if row["max_abs_diff"] == 0
            else f"DIFFERS max {row['max_abs_diff']:.3e} in {len(row['differs'])} of {row['members']}"
        )
        lines.append(f"{op:<18} {verdict}")
    return lines


REQUIRED = ("gdn", "qsa", "moe", "hyper_connection", "ple")


def missing_ops(recorded: list[str]) -> list[str]:
    """Op rows that no hooked module belongs to: the served path did not call them through ``__call__``, so the probe saw nothing
    of them (a silent pass would be a false all-clear)."""
    seen = {op_of(name) for name in recorded}
    return [op for op in REQUIRED if op not in seen]
