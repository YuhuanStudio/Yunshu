"""A/B verdicts: the pure part of ``yunshu-verify ab`` (statistics, capture comparison, suites, verdict text).

The statistics are the old harness's ``scripts/verify/analyze.speed_compare`` and ``noisy_cells`` with their constants:
paired per-round deltas, noise = half the range of the deltas (robust confirmation: 1.4826 x MAD, also of each arm's own
spread), a regression = worse than ``max(tol, noise)`` with all but one round pointing the same way (and, for a time metric,
a change of at least 5 ms), and a speed verdict whose noise is above 5 % is INCONCLUSIVE, never PASS. Nothing here does I/O.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Collection, Iterable
from typing import Any, cast

from .copied import aggregate, display
from .executors import golden
from .runner import tally_line

# a speed verdict needs every metric's noise at or below this (percent of the median)
NOISE_MAX_PCT = 5.0
NOISE_MIN_ABS_S = (
    0.005  # a time metric whose noise is below this many seconds is timer jitter
)
# the warm TTFT floor of the paired cells (pairedspeed.WARM_FLOOR_MS): a restored prefix's TTFT jitters by ms
NOISE_WARM_ABS_S = 0.008
TOL_PCT = 2.0
CONFIRM_ROUNDS = 2
TIMING_RETRIES = (
    2  # a contended or paused timing round is rerun at most this many times
)

# stage -> what it needs. `arms`: the arms whose session runs the cells; the capture cells are compared between arms.
STAGES: dict[str, dict[str, Any]] = {
    "identity": {
        "arms": ("base", "cand", "candoff"),
        "cells": ("ab_identity",),
        "capture": True,
    },
    # the candidate only: a hit equals cold, and the restore / variant claims on servers that run on the candidate's tree
    "apc": {
        "arms": ("cand",),
        "cells": (
            "apc_hit_equals_cold",
            "apc_restore_p6",
            "apc_restore_variant_refusal",
        ),
    },
    "kld": {"arms": ("base", "cand"), "cells": ("ab_kld",), "capture": True},
    # fp32-reference KLD: capture jobs of scripts/kldcap (see abkld.py), not arm sessions
    "kld_ref": {"arms": (), "cells": (), "reference": True},
    "kld_ref_decode": {"arms": (), "cells": (), "reference": True},
    # paired speed on resident servers (pairedspeed.py): its own gpuq job, no arm-session cells
    "speed": {"arms": (), "cells": (), "reference": True},
    "speed_long": {
        "arms": ("base", "cand"),
        "cells": (
            "ab_speed_ttft_long",
            "ab_speed_decode_long",
            "ab_speed_followup_long",
        ),
        "timing": True,
    },
    # one cell of speed_long: the cold TTFT at the --ctx sizes (the other two long cells are ~25 min a side)
    "speed_ttft_long": {
        "arms": ("base", "cand"),
        "cells": ("ab_speed_ttft_long",),
        "timing": True,
    },
    "gspec_identity": {
        "arms": ("base", "cand", "candoff"),
        "cells": (
            "ab_gspec_identity",
            "ab_gspec_concurrent_identity",
            "ab_gspec_rows_2",
            "ab_gspec_rows_8",
            "ab_gspec_rows_16",
            "ab_gspec_rows_32",
        ),
        "capture": True,
    },
    "gspec_speed": {
        "arms": ("base", "cand"),
        "cells": ("ab_gspec_speed_decode",),
        "timing": True,
    },
    "smoke": {"arms": ("base", "cand"), "cells": ("ab_smoke",), "capture": True},
    "probe": {"arms": ("base", "cand"), "cells": ("ab_probe",), "capture": True},
    # own arms (basepin / candpin): the server runs with the draft depth pinned (VERIFY_PIN_DEPTH), so the accepted length is deterministic
    "proxy": {
        "arms": ("basepin", "candpin"),
        "cells": ("ab_proxy", "ab_declp"),
        "capture": True,
    },
    # M12: teacher-forced agent transcripts (per-turn gold logprob + top-k KLD) and the grammar validity rate; no pin needed, nothing is sampled
    "agentic": {"arms": ("base", "cand"), "cells": ("ab_agentic",), "capture": True},
    # M13: the fixed text corpus embedded by each arm, compared by cosine (embedding models only; a chat model is N/A)
    "modal": {"arms": ("base", "cand"), "cells": ("ab_embed",), "capture": True},
    "memory": {"arms": ("base", "cand"), "cells": ("ab_memory",), "capture": True},
    "memory_long": {
        "arms": ("base", "cand"),
        "cells": ("ab_memory_long",),
        "capture": True,
    },
    "longqa": {"arms": ("base", "cand"), "cells": ("ab_needle",), "capture": True},
    # decode speed under concurrency: one and two simultaneous warm streams on paired resident servers (pairedspeed.conc_workloads), tolerance 5 %
    "conc": {"arms": (), "cells": (), "reference": True, "tol": 5.0},
    # paired accuracy through scripts/research/accuracy/paired_eval.py, one gpuq job per arm (see abquality.py)
    "quality": {"arms": (), "cells": (), "reference": True},
    "round_profile": {
        "arms": ("cand",),
        "cells": ("ab_round_profile",),
        "diagnostic": True,
    },
}
ORDER = [
    "smoke",
    "probe",
    "proxy",
    "agentic",
    "modal",
    "identity",
    "apc",
    "quality",
    "kld",
    "kld_ref",
    "kld_ref_decode",
    "speed",
    "speed_long",
    "speed_ttft_long",
    "conc",
    "memory",
    "memory_long",
    "longqa",
    "gspec_identity",
    "gspec_speed",
    "round_profile",
]
STAGES = {k: STAGES[k] for k in ORDER}
# yv suite names, restricted to what `ab` runs today. A name that is a yv stage `ab` does not port is refused (exit 2), never skipped.
SUITES = {
    "quick": ("smoke", "probe", "identity", "apc", "kld", "speed"),
    "tiny": ("smoke", "identity", "apc", "speed", "memory"),
    # the stages `--device m3` can run on the helper Mac
    "tiny-correctness": ("smoke", "identity", "apc"),
    "full": ("smoke", "identity", "apc", "quality", "kld", "speed", "memory"),
    "long": ("identity", "apc", "speed_long", "memory_long", "longqa", "conc"),
    "long-gate": ("identity", "apc", "conc"),
    "memory": ("smoke", "identity", "memory"),
    "probe": ("probe",),
    "proxy": ("proxy",),
    "agentic": ("agentic",),
    "modal": ("modal",),
    "quality": ("quality",),
    "quality-think": ("quality",),
    "console-identity": ("identity", "apc"),
    "decode": ("smoke", "probe", "identity", "apc", "speed"),
    "prefill": ("smoke", "identity", "apc", "kld", "speed"),
    "scheduler": ("smoke", "identity", "apc", "kld", "speed"),
    "zh": ("identity", "speed"),
    "kld": ("kld",),
    "kld-ref": ("kld_ref",),
    "kld-decode": ("kld_ref_decode",),
    "long-speed": ("speed_long",),
    "ttft-long": ("speed_ttft_long",),
    "round_profile": ("round_profile",),
    "spec": ("gspec_identity", "gspec_speed"),
}
GSPEC_STAGES = (
    "gspec_identity",
    "gspec_speed",
)  # generic-layer speculation: the candidate's drafter hints apply
STAGE_ALIASES = {"speed-long": "speed_long"}
OLD_STAGES = (
    "preflight",
    "probe",
    "smoke",
    "identity",
    "apc",
    "quality",
    "kld",
    "kld_decode",
    "speed",
    "memory",
    "longqa",
    "conc",
    "round_profile",
    "round-golden",
    "console",
    "deployment",
    "deployment-idle",
    "service_deploy",
    "telemetry-tiny",
    "telemetry",
    "toolparse",
    "phaseb-identity",
    "phaseb-speed",
    "ttft_profile",
    "ssd_ttft",
    "ssd_ttft_profile",
    "multimodal",
    "modelprobe",
    "lane_bandwidth",
    "jump_forward",
    "ngram",
    "client_compat",
    "respfeat",
    "websearch",
    "rerank",
    "snapshot",
    "embedding",
    "priorart",
    "evals",
    "tavily",
    "searchrank",
    "qwen4_mtp",
)


def parse_suite(spec: str) -> tuple[str, list[str]]:
    """``quick`` -> its stages; ``identity,speed`` -> that ladder in canonical order. Unknown or not-yet-ported names raise ValueError."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty suite")
    if len(parts) == 1 and parts[0] in SUITES:
        return parts[0], list(SUITES[parts[0]])
    stages = [STAGE_ALIASES.get(p, p) for p in parts]
    bad = [p for p in stages if p not in STAGES]
    if bad:
        ported = sorted(set(SUITES) | set(STAGES))
        port = [
            p
            for p in bad
            if p in OLD_STAGES or p in ("full", "long", "followup", "tiny", "memory")
        ]
        raise ValueError(
            f"{bad} is not a suite or stage of `yunshu-verify ab` (suites {sorted(SUITES)}, stages {sorted(STAGES)})"
            + (
                f"; {port} exists in yv but is not ported yet (see docs/research/verify2/AB_PARITY.md), so it is refused rather than skipped"
                if port
                else ""
            )
            + ("" if port else f"; ported: {ported}")
        )
    ordered = [s for s in STAGES if s in stages]
    return ",".join(ordered), ordered


# -- speed statistics (ported unchanged from scripts/verify/analyze.py) -------------------------------------------------------
def pct(a: float, b: float) -> float:
    return (b / a - 1.0) * 100.0


# Mann-Whitney with 3 per arm cannot reach p < 0.05 (smallest two-sided p 0.10); 4 per arm can (0.029)
MIN_ROUNDS = 4
DEFAULT_ROUNDS = 4


def power_problems(rounds: int, stages) -> list[str]:
    """M30, before submit: a rounds-protocol (timing) stage with fewer than MIN_ROUNDS paired rounds can never reach significance, so it is
    a configuration error, not an INCONCLUSIVE verdict after the GPU minutes."""
    timing = [s for s in stages if STAGES[s].get("timing")]
    if timing and rounds < MIN_ROUNDS:
        return [
            f"{rounds} paired rounds cannot reach significance for {timing}: at least {MIN_ROUNDS} (--reps) are needed"
        ]
    return []


def mad(xs: list[float]) -> float:
    m = statistics.median(xs)
    return statistics.median([abs(x - m) for x in xs])


def compare_metric(
    key: str,
    base: list[float],
    cand: list[float],
    *,
    higher: bool,
    time_metric: bool,
    tol_pct: float = TOL_PCT,
    robust: bool = False,
) -> dict:
    """One metric over paired rounds: medians, paired deltas, noise, limit and the verdict (regression / improvement / neutral)."""
    n = len(base)
    deltas = [pct(a, b) for a, b in zip(base, cand, strict=True)]
    med = pct(statistics.median(base), statistics.median(cand))
    noise = (max(deltas) - min(deltas)) / 2.0 if n > 1 else 0.0
    if robust:
        med = statistics.median(deltas)
        arm = [100.0 * mad(v) / statistics.median(v) for v in (base, cand)]
        noise = 1.4826 * max([mad(deltas), *arm])
    worse = -med if higher else med  # positive = candidate worse
    limit = max(tol_pct, noise)
    # a few rounds under-estimate noise: a regression needs all but one round pointing the same way, and a time metric a change
    # of at least 5 ms (a percentage of a 20 ms TTFT is timer jitter)
    agree = sum((-d if higher else d) > 0 for d in deltas) >= max(1, n - 1)
    small = (
        time_metric
        and abs(statistics.median(cand) - statistics.median(base)) < NOISE_MIN_ABS_S
    )
    verdict = (
        "regression"
        if worse > limit and agree and not small
        else ("improvement" if -worse > limit and not small else "neutral")
    )
    # Perfherder-style second gate (M28): significant AND above the magnitude floor. A consistent but small change is
    # reported, never a regression
    real_under_floor = (
        verdict == "neutral"
        and 0 < worse <= limit
        and agree
        and n >= MIN_ROUNDS
        and not small
    )
    return {
        "real_under_floor": real_under_floor,
        "metric": key,
        "base_median": round(statistics.median(base), 4),
        "cand_median": round(statistics.median(cand), 4),
        "delta_pct": round(med, 2),
        "round_deltas_pct": [round(d, 2) for d in deltas],
        "noise_pct": round(noise, 2),
        "limit_pct": round(limit, 2),
        "n": n,
        "verdict": verdict,
    }


def speed_compare(
    series: dict[str, dict], tol_pct: float = TOL_PCT, robust_keys: Iterable[str] = ()
) -> dict:
    """``series[key] = {"base": [...], "cand": [...], "unit": "s"|"tok/s"}`` (one value per round, paired by index).

    A key missing a round of either arm is reported missing (never dropped). ``robust_keys`` are judged with the confirmation
    statistics (median of the deltas, MAD noise)."""
    rows, regress, missing = [], [], []
    robust = set(robust_keys)
    for key in sorted(series):
        s = series[key]
        b, c = s["base"], s["cand"]
        if not b or not c or len(b) != len(c):
            missing.append(f"{key}: {len(b)} base / {len(c)} cand rounds")
            continue
        row = compare_metric(
            key,
            b,
            c,
            higher=s["unit"] != "s",
            time_metric=s["unit"] == "s",
            tol_pct=tol_pct,
            robust=key in robust,
        )
        row.update(s.get("copy_result", aggregate([])))
        rows.append(row)
        if row["verdict"] == "regression":
            regress.append(row)
    return {
        "ok": not regress and not missing and bool(rows),
        "cells": rows,
        "regressions": regress,
        "missing": missing,
        "tol_pct": tol_pct,
    }


def noisy_cells(
    rows: Iterable[dict], series: dict[str, dict], max_pct: float = NOISE_MAX_PCT
) -> list[dict]:
    """The rows whose noise is above the bound; for a time metric also an absolute spread above 5 ms."""
    out = []
    for r in rows:
        if r["noise_pct"] <= max_pct:
            continue
        if series[r["metric"]]["unit"] == "s" and r["noise_pct"] / 100.0 * max(
            r["base_median"], r["cand_median"]
        ) <= (
            NOISE_WARM_ABS_S if r["metric"].startswith("ttft_warm") else NOISE_MIN_ABS_S
        ):
            continue
        out.append(r)
    return out


def series_of(
    metrics: list[dict], cells: Collection[str] | None = None
) -> dict[str, dict]:
    """Per-round metric events of the arms (``arm``, ``round``, ``name``, ``ctx``, ``value``, ``unit``) -> speed_compare input.
    Only timing metrics (kind ``timing``) take part; a round is a pair only when both arms have it."""
    by: dict[str, dict] = {}
    for m in metrics:
        if (
            m.get("kind") != "timing"
            or m.get("arm") not in ("base", "cand")
            or (cells is not None and m.get("cell_id") not in cells)
        ):
            continue
        # a size is the cell's own label (facts); the token count of a nonce-prefixed prompt varies by a few tokens between requests
        tag = m.get("size") or m.get("ctx")
        key = f"{m['name']}@{tag}" if tag else m["name"]
        s = by.setdefault(
            key,
            {
                "unit": m.get("unit", "s"),
                "cell": m.get("cell_id"),
                "rounds": {},
                "copies": [],
            },
        )
        s["rounds"].setdefault(int(m["round"]), {})[m["arm"]] = float(m["value"])
        s["copies"].append(m)
    out = {}
    for key, s in by.items():
        paired = [
            r for _, r in sorted(s["rounds"].items()) if "base" in r and "cand" in r
        ]
        unpaired = len(s["rounds"]) - len(paired)
        out[key] = {
            "unit": s["unit"],
            "cell": s["cell"],
            "base": [r["base"] for r in paired],
            "cand": [r["cand"] for r in paired],
            "unpaired_rounds": unpaired,
            "copy_result": aggregate(s["copies"]),
            "rounds": [
                i for i, r in sorted(s["rounds"].items()) if "base" in r and "cand" in r
            ],
        }
    return out


# -- identity / kld captures ------------------------------------------------------------------------------------------------
def compare_digests(
    base: dict,
    cand: dict,
    *,
    strict: bool,
    a_name: str = "base",
    b_name: str = "cand",
    followup_drift_ok: bool = False,
    input_change_ok: bool = False,
    arith_change_ok: bool = False,
) -> dict:
    """Greedy digests of two arms. Every item of ``base`` must be in ``cand`` with the same digest and the same prompt tokens
    (a changed tokenization is a mismatch, never silent). ``strict`` (spec on vs off: one version) also needs bit-equal logprobs;
    otherwise a logprob difference on equal tokens is reported as cross-version drift."""
    bad: list[Any] = []
    drift: list[Any] = []
    arith: list[str] = []
    worst, n, followup, changed = 0.0, 0, [], []
    for name, a in base.items():
        b = cand.get(name)
        n += 1
        if b is None:
            bad.append(f"{name}: missing in {b_name}")
            continue
        if (
            not a.get("digest")
            or not b.get("digest")
            or not a.get("n")
            or not b.get("n")
        ):
            bad.append(
                f"{name}: no digest or no tokens in {a_name if not a.get('digest') else b_name}"
            )
            continue
        if a.get("prompt_tokens") != b.get("prompt_tokens"):
            row = f"{name}: prompt tokens differ ({a.get('prompt_tokens')} vs {b.get('prompt_tokens')})"
            if input_change_ok and not strict:
                changed.append(
                    row
                    # a deliberate tokenization change: listed, and the item leaves the comparison
                )
                n -= 1
            else:
                bad.append(row)
            continue
        if (
            followup_drift_ok
            and not strict
            and name.endswith("@turn2")
            and a["n"] == b["n"]
            and a["digest"] != b["digest"]
        ):
            # the follow-up resumes from the reply's decode KV, which may differ numerically from a re-prefill (user decision 2026-11-02)
            followup.append(name)
            continue
        if a["digest"] != b["digest"] or a["n"] != b["n"]:
            i = next(
                (
                    i
                    for i, (x, y) in enumerate(
                        zip(a["tokens"], b["tokens"], strict=False)
                    )
                    if x != y
                ),
                min(len(a["tokens"]), len(b["tokens"])),
            )
            (arith if arith_change_ok and not strict else bad).append(
                f"{name}: tokens differ at position {i} ({a['n']} vs {b['n']} tokens)"
            )
            continue
        if not a.get("logprobs") or not b.get("logprobs"):
            if (
                strict
            ):  # spec on vs off needs bit-equal logprobs: no logprobs is no evidence
                bad.append(f"{name}: logprobs missing")
            continue
        d = max(
            (abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"], strict=False)),
            default=0.0,
        )
        worst = max(worst, d)
        if d != 0.0:
            (bad if strict else drift).append(
                f"{name}: logprobs differ by {d:.3g}"
                if strict
                else {"item": name, "max_abs_dlp": d}
            )
    return {
        "compared": n,
        "mismatches": bad,
        "drift": drift,
        "followup_drift": followup,
        "input_changed": changed,
        "arith_changed": arith,
        "max_abs_dlp": worst,
        "ok": n > 0 and not bad,
    }


def compare_logprobs(
    base: dict, cand: dict, params: dict
) -> tuple[list[str], list[dict]]:
    """KL(base || cand) per window, top-1 agreement and realized-logprob difference, against the cell's bounds."""
    return golden._compare_logprobs(cand, base, params)


# -- engagement --------------------------------------------------------------------------------------------------------------
ENGAGED_MODES = (
    "dflash",
    "mtp",
    "off",
    "ngram",
    "head",
    "draftlm",
    "assistant",
)  # generic-layer row drafters too
_ENGAGED_RE = re.compile(
    r"Batch runner: [^\n]*?draft=(" + "|".join(ENGAGED_MODES) + r")\b"
)


def engaged_spec_mode(log: str) -> str | None:
    """The speculative mode the engine's own log says is running (``ENGAGED_MODES``), read from the last runner line."""
    found = _ENGAGED_RE.findall(log)
    return found[-1] if found else None


# -- speculation counters (gspec stages) -------------------------------------------------------------------------------------
# prompts that repeat their own text: the n-gram window must draft and accept on them
COPY_PREFIX = "copy_"


def prompt_names(params: dict) -> list[str]:
    """The prompt names of a cell (``prompt`` for digest cells, ``prompts`` for decode cells)."""
    return [p["name"] for p in (params.get("prompt") or params.get("prompts") or [])]


tiny_no_accept_reason = (
    "tiny checkpoint: its MTP head is random (nothing is accepted), so spec on == spec off compares plain rows; "
    "not applicable on this tier, the acceptance proof is the real-model cell"
)


no_draft_reason = (
    "this checkpoint ships no drafter that drafts (catalog trait no_draft: no MTP head, no drafter on disk), so spec on == spec off compares plain rows; "
    "not applicable on this model, the acceptance proof is a model whose drafter drafts"
)


def na_reason_of(tiny: bool, na_reason: str | None) -> str | None:
    """Why an engaged-but-never-drafted cell is not applicable (None: it is a failure)."""
    return na_reason or (tiny_no_accept_reason if tiny else None)


def spec_gate(
    counts: dict[str, dict | None],
    *,
    spec_on: bool,
    expect: list[str],
    tiny: bool = False,
    na_reason: str | None = None,
) -> tuple[list[str], dict]:
    """The speculation counters of one arm (``counts``: prompt -> summed ``spec_sum``, None when the response carried none).

    spec on (``cand``): every copy prompt drafted and accepted; spec off (``candoff``): nothing drafted. Every expected prompt must
    carry counters (fails closed). ``tiny``: a random-weight tier whose head never accepts reports not applicable instead of failing the
    acceptance check (the off-arm and the counter checks stay). Returns (failures, numbers per prompt)."""
    fail, nums = [], {}
    for name in expect:
        c = counts.get(name)
        if c is None or c.get("missing") or not c.get("responses"):
            fail.append(
                f"{name}: no speculation counters in the response (x_yunshu.speculative), so speculation cannot be shown"
            )
            continue
        d, a = c["drafted"], c["accepted"]
        nums[name] = {
            "drafted": d,
            "accepted": a,
            "accept_rate": round(a / d, 3) if d else None,
            **(
                {"per_depth": depth_rates(c["per_depth"])} if c.get("per_depth") else {}
            ),
        }
        if not spec_on:
            if d:
                fail.append(f"{name}: spec-off arm drafted {d} tokens (must be 0)")
        elif (
            name.startswith(COPY_PREFIX)
            and (d == 0 or a == 0)
            and na_reason_of(tiny, na_reason)
        ):
            nums[name]["not_applicable"] = na_reason_of(tiny, na_reason)
        elif name.startswith(COPY_PREFIX) and (d == 0 or a == 0):
            fail.append(
                f"{name}: drafter engaged by label but never drafted/accepted (drafted {d}, accepted {a})"
            )
    if spec_on and not any(n.startswith(COPY_PREFIX) for n in expect):
        fail.append("no copy_* prompt to show speculation on")
    return fail, nums


def sum_depth(rows: Iterable[dict]) -> list[list[int]]:
    """Per draft position [drafted, accepted] over several counter records."""
    total: list[list[int]] = []
    for c in rows:
        for pos, (d, a) in enumerate(c.get("per_depth") or []):
            while len(total) <= pos:
                total.append([0, 0])
            total[pos][0] += int(d)
            total[pos][1] += int(a)
    return total


def depth_rates(rows: Iterable[Iterable[int]] | None) -> list[list[Any]]:
    """[[position, drafted, accepted, rate]] per draft position (rate None when nothing drafted there)."""
    return [
        [pos, d, a, round(a / d, 3) if d else None]
        for pos, (d, a) in enumerate(rows or [])
    ]


def spec_cell_gate(
    items: dict[str, dict | None],
    *,
    spec_on: bool,
    tiny: bool = False,
    na_reason: str | None = None,
) -> tuple[list[str], dict]:
    """The speculation counters of one identity cell over all its items (``items``: item -> its response's counters, None when
    absent). A candidate that engaged a drafter must have drafted and accepted somewhere in the cell, else base == cand compared plain
    rows with plain rows; the spec-off arm must have drafted nothing. A response without counters fails closed."""
    missing = [
        n
        for n, c in items.items()
        if c is None or c.get("missing") or not c.get("responses")
    ]
    if missing or not items:
        return [
            f"no speculation counters in the response (x_yunshu.speculative) of {missing[:4] or 'any item'}, so speculation cannot be shown"
        ], {}
    rows = cast("list[dict[str, Any]]", list(items.values()))
    drafted = sum(int(c.get("drafted") or 0) for c in rows)
    accepted = sum(int(c.get("accepted") or 0) for c in rows)
    nums = {
        "drafted": drafted,
        "accepted": accepted,
        "accept_rate": round(accepted / drafted, 3) if drafted else None,
        **({"per_depth": depth_rates(depth)} if (depth := sum_depth(rows)) else {}),
    }
    if not spec_on:
        return (
            [f"spec-off arm drafted {drafted} tokens (must be 0)"] if drafted else []
        ), nums
    if not drafted or not accepted:
        # a random head (tiny) or no drafter at all (no_draft) accepts nothing: reported, never a failure of that tier
        if why := na_reason_of(tiny, na_reason):
            return [], {**nums, "not_applicable": why}
        return [
            f"the drafter was engaged but never drafted/accepted in this cell (drafted {drafted}, accepted {accepted}): spec on == spec off compared plain rows"
        ], nums
    return [], nums


def spec_en(spec: dict) -> str:
    """``{arm: {cell: {prompt: numbers}}}`` as one verdict line (per draft position: ``d1 a/n`` accepted of drafted)."""
    return "; ".join(
        f"{arm} {cell}/{p} drafted {c['drafted']} accepted {c['accepted']} (rate {c['accept_rate']})"
        + (
            " by depth "
            + " ".join(f"d{pos + 1} {a}/{d}" for pos, d, a, _ in c["per_depth"])
            if c.get("per_depth")
            else ""
        )
        for arm, cells in spec.items()
        for cell, prompts in cells.items()
        for p, c in prompts.items()
    )


# -- verdict -----------------------------------------------------------------------------------------------------------------
EXIT = {
    "PASS": 0,
    "FAIL": 1,
    "INFRA_ERROR": 2,
    "INCOMPLETE": 2,
    # the operator cancelled a job: no verdict, and not an infrastructure failure
    "CANCELLED": 5,
    "INCONCLUSIVE": 3,
    # `ab` ended without running a suite (impact says unaffected, every stage dropped): never 0, only PASS is 0
    "NO_VERDICT": 4,
    # every stage did not apply: no PASS / FAIL was reached, so the exit is never 0
    "N/A": 4,
}


def overall(
    stages: list[dict], planned: list[str], infra: str = "", cancelled: str = ""
) -> tuple[str, int]:
    done = {s["name"]: s for s in stages}
    rows = [done.get(n) or {"name": n, "status": "NOT_RUN"} for n in planned]
    if cancelled:
        return "CANCELLED", EXIT["CANCELLED"]
    if infra:
        return "INFRA_ERROR", 2
    if any(r["status"] == "FAIL" for r in rows):
        return "FAIL", 1
    if any(r["status"] == "INFRA" for r in rows):
        return (
            "INFRA_ERROR",
            2,
            # an arm that did not run is the tool's or the environment's problem, not a verdict
        )
    if any(r["status"] == "INCONCLUSIVE" for r in rows):
        return "INCONCLUSIVE", 3  # untrusted evidence: neither a pass nor a regression
    live = [
        r for r in rows if r["status"] != "N/A"
    ]  # a stage that does not apply (no tools on the card) proves nothing either way
    if not live:
        return "N/A", EXIT["N/A"]
    if all(r["status"] == "PASS" for r in live):
        return "PASS", 0
    return "INCOMPLETE", 2


def infra_cause(stages: list[dict], planned: list[str]) -> str:
    """Why a run with no raised error ended INFRA_ERROR: the reasons of its INFRA stages (a run never ends INFRA with an empty cause)."""
    parts = [
        f"{s['name']}: {'; '.join(str(r) for r in (s.get('reasons') or [])[:3]) or 'no reason recorded'}"
        for s in stages
        if s.get("status") == "INFRA" and s["name"] in planned
    ]
    return (
        " | ".join(parts)[:600]
        or "no stage recorded a cause (a stage ended INFRA without reasons)"
    )


def numbers_en(s: dict) -> str:
    text, spec = _numbers_text(s), (s.get("numbers") or {}).get("spec")
    return "; ".join(x for x in (text, spec_en(spec) if spec else "") if x)


def _numbers_text(s: dict) -> str:
    n = s.get("numbers") or {}
    if s["name"] in ("speed", "speed_long", "speed_ttft_long", "gspec_speed") and n.get(
        "cells"
    ):
        parts = [
            f"{c['metric']} {c['base_median']}->{c['cand_median']} ({c['delta_pct']:+.1f}%, noise +-{c['noise_pct']:.1f}%, rounds {c['round_deltas_pct']}; copied {display(c)})"
            for c in n["cells"]
        ]
        cf = n.get("confirmation")
        if cf:
            parts.append(
                f"initial: regression in {len(cf['initial_regressions'])} metric(s) ({', '.join(f'{r["metric"]} {r["delta_pct"]:+.1f}%' for r in cf['initial_regressions'])}); "
                f"{cf['extra_rounds']} confirmation rounds (median of paired deltas, MAD noise); confirmed: {cf['confirmed_verdict']}"
            )
        return "; ".join(parts)
    if s["name"] in ("speed", "conc") and n.get("pairs"):
        parts = [
            f"{r['metric']} {r.get('base_median')}->{r.get('cand_median')} ({r.get('delta_pct', 0):+.1f}%, 95% CI {r.get('ci_pct')}, {r['n_pairs']} pairs, {r['verdict']}; copied {display(r)})"
            for r in n["pairs"]
            if r.get("n_pairs")
        ]
        return (
            "; ".join(parts)
            + ("; one arm resident at a time" if n.get("resident") is False else "")
            + (
                "; SHORT-ONLY: no 32K+ cell, says nothing about long contexts"
                if n.get("short_only")
                else ""
            )
        )
    if s["name"] in ("identity", "gspec_identity"):
        return "; ".join(
            f"{k} {n[k]['compared']} items, {len(n[k]['mismatches'])} mismatches"
            for k in ("base_vs_cand", "spec_on_vs_off")
            if isinstance(n.get(k), dict)
        ) + (f"; engaged {n['engaged_spec_mode']}" if "engaged_spec_mode" in n else "")
    if s["name"] == "kld" and n.get("windows"):
        return "; ".join(
            f"{w['name']} kld {w['kld']:.5f} top1 {w['top1']:.4f}" for w in n["windows"]
        )
    if s["name"] == "apc" and n.get("hits"):
        return f"cached_tokens repeat {n['hits'].get('repeat')} partial {n['hits'].get('partial')}"
    return ""


def render_md(v: dict) -> str:
    zh = {
        "PASS": "通過",
        "FAIL": "失敗",
        "INCONCLUSIVE": "無法判定（量測不可信，不是通過也不是回歸）",
        "INFRA_ERROR": "基礎設施錯誤",
        "CANCELLED": "操作員取消",
        "INCOMPLETE": "未完成",
        "N/A": "不適用",
    }[v["overall"]]
    mark = {
        "PASS": "通過",
        "FAIL": "失敗",
        "INCONCLUSIVE": "無法判定",
        "NOT_RUN": "未執行",
        "INFRA": "基礎設施錯誤",
        "N/A": "不適用",
    }
    lines = [
        f"# 驗證結論：{v['label']}",
        "",
        f"- 判定：**{zh}**（exit {v['exit_code']}）",
        f"- 基準：{v['base']['spec']} @ {v['base']['key']}",
        f"- 候選：{v['cand']['spec']} @ {v['cand']['key']}",
        f"- 模型：{v['model']}　suite：{v['suite']}",
        f"- 環境變數：共用 {v['env'] or '無'}；候選 {v['cand_env'] or '無'}；基準 {v['base_env'] or '無'}",
    ]
    if v["infra_error"]:
        lines.append(f"- 基礎設施錯誤：{v['infra_error']}")
    if v.get("cancelled"):
        lines.append(f"- 操作員取消：{v['cancelled']}")
    if v.get("unported"):
        lines.append(
            f"- 此 suite 未含 yv 的階段：{', '.join(v['unported'])}（尚未移植）"
        )
    lines.append(f"- GPU 分鐘：{v['gpu_minutes']}　載入次數：{v['loads']}")
    lines += ["", "## 各階段", ""]
    for s in v["stages"]:
        why = "；".join(str(x)[:160] for x in s["reasons"][:3])
        lines.append(
            f"- {s['name']}：{mark.get(s['status'], s['status'])}"
            + (f"（{why}）" if why else "")
        )
    lines += [
        "",
        "## PERF_TREND block",
        "",
        "```",
        f"verify {v['label']}: base {v['base']['key']} vs cand {v['cand']['key']} on {v['model']}, suite {v['suite']} -> {v['overall']}",
        "  " + tally_line([s["status"] for s in v["stages"]], "stages"),
    ]
    if v["cand_env"] or v["env"] or v["base_env"]:
        lines.append(
            f"env: shared {v['env']} cand {v['cand_env']} base {v['base_env']}"
        )
    for s in v["stages"]:
        extra, why = numbers_en(s), "; ".join(str(x)[:200] for x in s["reasons"][:3])
        lines.append(
            f"  {s['name']}: {s['status']}"
            + (f" - {extra}" if extra else "")
            + (f" [{why}]" if why else "")
        )
    lines.append(
        f"jobs: {', '.join(v['jobs']) or 'none'}  (rounds {v.get('rounds')}, run {v.get('run_id')})"
    )
    lines.append("```")
    return "\n".join(lines) + "\n"


# -- memory, needle, quality comparisons (ported from scripts/verify/analyze.py) ------------------------------------------------
MEM_TOL_PCT = 3.0
MEM_ABS_GIB = 0.25


MEM_GATED = (
    "mem_peak_gib",  # Metal peak during the request
    "mem_active_gib",  # Metal active bytes after it (no allocator cache in it)
    "mem_idle_active_gib",
    "mem_idle_other_gib",
    "mem_idle_footprint_gib",  # the process footprint after the idle-release window
    # evidence only, never gated: mem_idle_excess_gib, mem_footprint_gib (right after a request it carries the allocator cache and the loaded state's ~1 GiB run-to-run spread), mem_cache_gib
)
MEM_EVIDENCE = ("mem_footprint_gib", "mem_cache_gib")
# after the idle release two arms' footprints matched in the 32K owner probe; half a GiB is above the loaded-state noise that remains
MEM_IDLE_FOOTPRINT_GIB = 0.5
MEM_OWNER_PREFIX = "mem_idle_owner_gib:"
# the idle end states of two arms differ by no more than this (flat: they are not percentages of the model)
MEM_IDLE_ABS_GIB = 0.21


def _memory_limit(name: str, base: float, tol_pct: float, abs_gib: float) -> float:
    key = name.split("@")[0]
    if key in ("mem_idle_active_gib", "mem_idle_other_gib"):
        return MEM_IDLE_ABS_GIB
    if key == "mem_idle_footprint_gib":
        return MEM_IDLE_FOOTPRINT_GIB
    if key.startswith(
        MEM_OWNER_PREFIX
    ):  # an owner may grow with its own size (a cache holds what it stored), 1% of it
        return max(MEM_IDLE_ABS_GIB, base * 0.01)
    return base * tol_pct / 100.0 + abs_gib


def memory_compare(
    base: dict[str, float],
    cand: dict[str, float],
    tol_pct: float = MEM_TOL_PCT,
    abs_gib: float = MEM_ABS_GIB,
) -> dict:
    """Per memory metric: peak / footprint per rung may grow ``tol_pct`` + ``abs_gib``; the idle end states (Metal active,
    unattributed bytes, each owner) are compared directly with a flat limit. A metric missing in either arm is reported missing,
    never dropped."""
    rows, regress, missing = [], [], []
    for k in sorted(set(base) | set(cand)):
        if k not in base or k not in cand:
            missing.append(k)
            continue
        limit = _memory_limit(k, base[k], tol_pct, abs_gib)
        d = cand[k] - base[k]
        row = {
            "metric": k,
            "base_gib": round(base[k], 3),
            "cand_gib": round(cand[k], 3),
            "delta_gib": round(d, 3),
            "limit_gib": round(limit, 3),
        }
        rows.append(row)
        if d > limit:
            regress.append(row)
    return {
        "ok": bool(rows) and not regress and not missing,
        "cells": rows,
        "regressions": regress,
        "missing": missing,
    }


def needle_compare(base: dict, cand: dict, allowed: int = 1) -> dict:
    """Retrieval answers (``{ctx: {item: bool}}`` per arm): the net difference in correct items is at most ``allowed``; an item or a
    context missing in either arm is a failure."""
    per_ctx, missing, bt, ct, items = {}, [], 0, 0, 0
    for c in sorted(set(base) | set(cand)):
        bi, ci = base.get(c, {}), cand.get(c, {})
        ids = sorted(set(bi) | set(ci))
        miss = [i for i in ids if i not in bi or i not in ci]
        if miss or not ids:
            missing.append(f"{c}: items {miss or 'none'}")
        both = [i for i in ids if i in bi and i in ci]
        per_ctx[c] = [sum(bi[i] for i in both), sum(ci[i] for i in both), len(both)]
        bt += per_ctx[c][0]
        ct += per_ctx[c][1]
        items += len(both)
    net = ct - bt
    return {"items": items, "base_correct": bt, "cand_correct": ct, "net": net, "per_ctx": per_ctx, "missing": missing,
            "ok": items > 0 and not missing and abs(net) <= allowed, "allowed": allowed}  # fmt: skip


def quality_compare(
    base_rows: list[dict], cand_rows: list[dict], target_n: int, allowed: int = 1
) -> dict:
    """Paired accuracy: the net difference in correct answers is at most ``allowed`` and every item is scored in both arms."""

    def last(rows):
        d = {}
        for r in rows:
            if (
                r.get("kind") == "q"
                and not r.get("error")
                and r.get("correct") is not None
            ):
                d[r["id"]] = bool(r["correct"])
        return d

    b, c = last(base_rows), last(cand_rows)
    ids = sorted(set(b) & set(c))
    bc, cc = sum(b[i] for i in ids), sum(c[i] for i in ids)
    complete = len(ids) >= target_n
    net = cc - bc
    return {"n": len(ids), "target_n": target_n, "base_correct": bc, "cand_correct": cc, "net": net,
            "base_only": sum(1 for i in ids if b[i] and not c[i]), "cand_only": sum(1 for i in ids if c[i] and not b[i]),
            "complete": complete, "ok": complete and abs(net) <= allowed, "allowed": allowed}  # fmt: skip
