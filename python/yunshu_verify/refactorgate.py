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


PREFILL_KINDS = (
    "ttft_cold",
    "ttft_prefix",
)  # paired-speed workloads that are prefill kernels on a fresh prompt or a fresh tail
# Settings read only while the drafter is built or sized (engine.py -> serving_kernels / mtp_head / dflash_row / dspark): they cannot move a
# prompt-processing step or the first token (that comes from the prefill logits, before any draft), so an env-only A/B of one of them
# (same code on both arms) cannot move a warm TTFT either. Anything not listed keeps its warm cell.
DECODE_ONLY_ENV = ("YUNSHU_MTP_BLOCK_SIZE",)


def decode_only_env_change(
    base: str | None, cand: str | None, base_env, cand_env
) -> bool:
    """True when both arms run the same code and every setting that differs between the arms is in DECODE_ONLY_ENV (fails closed otherwise)."""
    if not base or base != cand:
        return False

    def keys(envs) -> dict[str, str]:
        return dict(e.split("=", 1) for e in envs or () if "=" in e)

    b, c = keys(base_env), keys(cand_env)
    diff = {k for k in b.keys() | c.keys() if b.get(k) != c.get(k)}
    return bool(diff) and diff <= set(DECODE_ONLY_ENV)


PREFILL_STAGES = ("speed_ttft_long",)  # a gpuq cell stage that is only cold TTFT


def has_prefill_speed(stages: list[str]) -> bool:
    return any(s in ("speed", *PREFILL_STAGES) for s in stages)


def prefill_skips(
    stages: list[str], results: list[dict], decode_only: bool = False
) -> tuple[list[str], list[str], str]:
    """(workload kinds to drop, stages to drop, why). Only when EVERY probed mode captured a prefill step with a non-empty KV
    (``prefill_nth`` >= 2) and its dispatch trace (kernel, grid, threadgroup) is identical: otherwise nothing is dropped (fails closed)."""
    bad = [
        r.get("mode", "?")
        for r in results
        if not (
            int(r.get("prefill_nth") or 1) >= 2
            and isinstance(r.get("dispatch_trace", {}).get("prefill"), dict)
            and r["dispatch_trace"]["prefill"].get("equal") is True
        )
    ]
    if not results or bad:
        return (
            [],
            [],
            (
                "prefill dispatch trace differs or was not probed on a non-empty KV"
                + (f" ({','.join(bad)})" if bad else "")
                + ": every TTFT cell runs"
            ),
        )
    drop = [s for s in stages if s in PREFILL_STAGES]
    if decode_only:
        return (
            [*PREFILL_KINDS, "ttft_warm"],
            drop,
            "identical code, only decode-only settings differ and the prefill trace is identical: every TTFT cell skipped (none can move)",
        )
    return (
        list(PREFILL_KINDS),
        drop,
        "prefill dispatch trace identical at a chunk with a non-empty KV: cold and cached-prefix TTFT cells skipped (the change cannot reach them)",
    )
