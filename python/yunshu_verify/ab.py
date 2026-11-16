"""A/B verdicts: the pure part of ``yunshu-verify ab`` (statistics, capture comparison, suites, verdict text).

The statistics are the old harness's ``scripts/verify/analyze.speed_compare`` and ``noisy_cells`` with their constants:
paired per-round deltas, noise = half the range of the deltas (robust confirmation: 1.4826 x MAD, also of each arm's own
spread), a regression = worse than ``max(tol, noise)`` with all but one round pointing the same way (and, for a time metric,
a change of at least 5 ms), and a speed verdict whose noise is above 5 % is INCONCLUSIVE, never PASS. Nothing here does I/O.
"""

from __future__ import annotations

import re
import statistics
import time
from collections.abc import Iterable

from .executors import golden

NOISE_MAX_PCT = 5.0  # a speed verdict needs every metric's noise at or below this (percent of the median)
NOISE_MIN_ABS_S = (
    0.005  # a time metric whose noise is below this many seconds is timer jitter
)
TOL_PCT = 2.0
CONFIRM_ROUNDS = 2
TIMING_RETRIES = (
    2  # a contended or paused timing round is rerun at most this many times
)

# stage -> what it needs. `arms`: the arms whose session runs the cells; the capture cells are compared between arms.
STAGES = {
    "identity": {
        "arms": ("base", "cand", "candoff"),
        "cells": ("ab_identity",),
        "capture": True,
    },
    "apc": {"arms": ("cand",), "cells": ("apc_hit_equals_cold",)},
    "kld": {"arms": ("base", "cand"), "cells": ("ab_kld",), "capture": True},
    "speed": {
        "arms": ("base", "cand"),
        "cells": ("ab_speed_ttft", "ab_speed_decode"),
        "timing": True,
    },
    "speed_long": {
        "arms": ("base", "cand"),
        "cells": ("ab_speed_ttft_long", "ab_speed_decode_long"),
        "timing": True,
    },
    "gspec_identity": {
        "arms": ("base", "cand", "candoff"),
        "cells": ("ab_gspec_identity", "ab_gspec_concurrent_identity"),
        "capture": True,
    },
    "gspec_speed": {
        "arms": ("base", "cand"),
        "cells": ("ab_gspec_speed_decode",),
        "timing": True,
    },
    "round_profile": {
        "arms": ("cand",),
        "cells": ("ab_round_profile",),
        "diagnostic": True,
    },
}
# yv suite names, restricted to what `ab` runs today. A name that is a yv stage `ab` does not port is refused (exit 2), never skipped.
SUITES = {
    "quick": ("identity", "apc", "kld", "speed"),
    "decode": ("identity", "apc", "speed"),
    "prefill": ("identity", "apc", "kld", "speed"),
    "scheduler": ("identity", "apc", "kld", "speed"),
    "zh": ("identity", "speed"),
    "kld": ("kld",),
    "long-speed": ("speed_long",),
    "round_profile": ("round_profile",),
    "spec": ("gspec_identity", "gspec_speed"),
}
GSPEC_STAGES = ("gspec_identity", "gspec_speed")  # generic-layer speculation: the candidate's drafter hints apply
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
    return {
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
        if (
            series[r["metric"]]["unit"] == "s"
            and r["noise_pct"] / 100.0 * max(r["base_median"], r["cand_median"])
            <= NOISE_MIN_ABS_S
        ):
            continue
        out.append(r)
    return out


def series_of(
    metrics: list[dict], cells: Iterable[str] | None = None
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
            key, {"unit": m.get("unit", "s"), "cell": m.get("cell_id"), "rounds": {}}
        )
        s["rounds"].setdefault(int(m["round"]), {})[m["arm"]] = float(m["value"])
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
            "rounds": [
                i for i, r in sorted(s["rounds"].items()) if "base" in r and "cand" in r
            ],
        }
    return out


# -- identity / kld captures ------------------------------------------------------------------------------------------------
def compare_digests(
    base: dict, cand: dict, *, strict: bool, a_name: str = "base", b_name: str = "cand"
) -> dict:
    """Greedy digests of two arms. Every item of ``base`` must be in ``cand`` with the same digest and the same prompt tokens
    (a changed tokenization is a mismatch, never silent). ``strict`` (spec on vs off: one version) also needs bit-equal logprobs;
    otherwise a logprob difference on equal tokens is reported as cross-version drift."""
    bad, drift, worst, n = [], [], 0.0, 0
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
            bad.append(
                f"{name}: prompt tokens differ ({a.get('prompt_tokens')} vs {b.get('prompt_tokens')})"
            )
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
            bad.append(
                f"{name}: tokens differ at position {i} ({a['n']} vs {b['n']} tokens)"
            )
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
    r"VLM batch runner: [^\n]*?draft=(" + "|".join(ENGAGED_MODES) + r")\b"
)


def engaged_spec_mode(log: str) -> str | None:
    """The speculative mode the engine's own log says is running (``ENGAGED_MODES``), read from the last runner line."""
    found = _ENGAGED_RE.findall(log)
    return found[-1] if found else None


# -- speculation counters (gspec stages) -------------------------------------------------------------------------------------
COPY_PREFIX = "copy_"  # prompts that repeat their own text: the n-gram window must draft and accept on them


def prompt_names(params: dict) -> list[str]:
    """The prompt names of a cell (``prompt`` for digest cells, ``prompts`` for decode cells)."""
    return [p["name"] for p in (params.get("prompt") or params.get("prompts") or [])]


def spec_gate(
    counts: dict[str, dict | None], *, spec_on: bool, expect: list[str]
) -> tuple[list[str], dict]:
    """The speculation counters of one arm (``counts``: prompt -> summed ``spec_sum``, None when the response carried none).

    spec on (``cand``): every copy prompt drafted and accepted; spec off (``candoff``): nothing drafted. Every expected prompt must
    carry counters (fails closed). Returns (failures, numbers per prompt)."""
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
        }
        if not spec_on:
            if d:
                fail.append(f"{name}: spec-off arm drafted {d} tokens (must be 0)")
        elif name.startswith(COPY_PREFIX) and (d == 0 or a == 0):
            fail.append(
                f"{name}: drafter engaged by label but never drafted/accepted (drafted {d}, accepted {a})"
            )
    if spec_on and not any(n.startswith(COPY_PREFIX) for n in expect):
        fail.append("no copy_* prompt to show speculation on")
    return fail, nums


def spec_en(spec: dict) -> str:
    """``{arm: {cell: {prompt: numbers}}}`` as one verdict line."""
    return "; ".join(
        f"{arm} {cell}/{p} drafted {c['drafted']} accepted {c['accepted']} (rate {c['accept_rate']})"
        for arm, cells in spec.items()
        for cell, prompts in cells.items()
        for p, c in prompts.items()
    )


# -- verdict -----------------------------------------------------------------------------------------------------------------
EXIT ={"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2, "INCOMPLETE": 2, "INCONCLUSIVE": 3}


def overall(stages: list[dict], planned: list[str], infra: str = "") -> tuple[str, int]:
    done = {s["name"]: s for s in stages}
    rows = [done.get(n) or {"name": n, "status": "NOT_RUN"} for n in planned]
    if infra:
        return "INFRA_ERROR", 2
    if any(r["status"] == "FAIL" for r in rows):
        return "FAIL", 1
    if any(r["status"] == "INFRA" for r in rows):
        return (
            "INFRA_ERROR",
            2,
        )  # an arm that did not run is the tool's or the environment's problem, not a verdict
    if any(r["status"] == "INCONCLUSIVE" for r in rows):
        return "INCONCLUSIVE", 3  # untrusted evidence: neither a pass nor a regression
    if all(r["status"] == "PASS" for r in rows):
        return "PASS", 0
    return "INCOMPLETE", 2


def numbers_en(s: dict) -> str:
    text, spec = _numbers_text(s), (s.get("numbers") or {}).get("spec")
    return "; ".join(x for x in (text, spec_en(spec) if spec else "") if x)


def _numbers_text(s: dict) -> str:
    n = s.get("numbers") or {}
    if s["name"] in ("speed", "speed_long", "gspec_speed") and n.get("cells"):
        parts = [
            f"{c['metric']} {c['base_median']}->{c['cand_median']} ({c['delta_pct']:+.1f}%, noise +-{c['noise_pct']:.1f}%, rounds {c['round_deltas_pct']})"
            for c in n["cells"]
        ]
        cf = n.get("confirmation")
        if cf:
            parts.append(
                f"initial: regression in {len(cf['initial_regressions'])} metric(s) ({', '.join(f'{r["metric"]} {r["delta_pct"]:+.1f}%' for r in cf['initial_regressions'])}); "
                f"{cf['extra_rounds']} confirmation rounds (median of paired deltas, MAD noise); confirmed: {cf['confirmed_verdict']}"
            )
        return "; ".join(parts)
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
        "INCOMPLETE": "未完成",
    }[v["overall"]]
    mark = {
        "PASS": "通過",
        "FAIL": "失敗",
        "INCONCLUSIVE": "無法判定",
        "NOT_RUN": "未執行",
        "INFRA": "基礎設施錯誤",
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


def now_label() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
