"""Paired speed A/B on resident servers: engine-side numbers, interleaved single requests, an adaptive stop.

Both arms (base and candidate) are loaded once and stay resident; the worker sends one request to each arm in turn (the order
alternates every block, ABBA), so drift in temperature, clocks and background load hits both arms alike. Each sample is one
non-streaming request whose numbers come from the engine's own response headers (``X-Yunshu-TTFT-Ms``, ``X-Yunshu-Decode-Tps``,
``X-Yunshu-Cached-Tokens``): no HTTP framing, no SSE parsing and no client clock in the decision. The client wall time is kept as a
secondary column.

The statistic is the paired delta ``(cand / base - 1)`` per block, summarised by its median with a percentile bootstrap confidence
interval. A metric keeps sampling until the interval decides it (entirely worse than the tolerance, or entirely within it, or entirely
better), or the pair cap or the time budget is reached; then it is INCONCLUSIVE with the interval it reached (its half-width is the
minimum detectable effect). Nothing about the pure part does I/O; ``worker`` is the only part that talks to servers.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import hashlib
import json
import math
import os
import pathlib
import random
import re
import statistics
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from . import tokensize
from .copied import aggregate, measure
from .executors.identity import facts, notes_text

TOL_PCT = 2.0  # a candidate may be this much worse (percent) and still pass
# fewer pairs (or arm swaps) than this cannot FAIL a 2% bound on their own: a t interval of 3 pairs called an identical Flash-Next tree +5.7% worse (fv2-aa-fn-1202, ttft_warm@32k)
SMALL_N = 8
# ... unless the whole interval also clears this much: a few pairs still convict a large effect (a 32K prefill that got 20% slower), never a 2% one
SMALL_N_EFFECT_PCT = 5.0
MIN_PAIRS = 10  # no decision before this many paired blocks
MIN_GROUPS = 4  # ... or, with one arm resident at a time, this many arm swaps
CHECK_EVERY = 4  # blocks between interval checks
BOOT = 2000  # bootstrap resamples
CONF = 0.95
DRIFT_MIN_N = 5  # samples of one residency needed to judge a trend
HALF_MIN = (
    4  # pairs each half-way residency needs before the halves replace the whole series
)
# server residencies per arm in a resident run: the load order alternates, and their medians are the clusters of the interval
RESIDENCIES = 4
RES_MIN = 2  # pairs a residency needs to count as one cluster (4 or more residencies)
# two-sided Student t, df 1..9 (a cluster-robust interval over K residencies has K-1 df)
T_CRIT = {
    0.95: (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262),
    0.99: (63.657, 9.925, 5.841, 4.604, 4.032, 3.707, 3.499, 3.355, 3.250),
}
DRIFT_RHO = 0.7  # |Spearman rho| of sample vs repeat index
DRIFT_GROWTH_PCT = (
    25.0  # and the later half's median differs from the earlier half's by this much
)
BUDGET_S = 780.0
# long warm cells: 1202 gemma ttft_warm@32k had a per-pair sd of ~3.8% (MDE +-3.43% at 7 pairs), so a 2% bound needs ~21 pairs; a pair is ~1 s of replays, never a prefill (the cold cell is capped at 5)
WARM_LONG_MAX_PAIRS = 24
# a warm replay may prefill at most this many prompt tokens again (full hits seen: 8128 of 8160, 32767 of 32768; the partial one: 30720 of 32768 = a 2048 tail)
WARM_TAIL_MAX = 256
# ttft_prefix@8k: per-pair spread 3.6% (27B) / 4.6% (Flash-Next) on recorded A/As; the 2% tolerance needs ~80 / ~250 pairs, and a pair is ~0.6 s, so 40 pairs left both INCONCLUSIVE at the cap
PREFIX_MAX_PAIRS = 240
# decode samples per cell when one arm is resident at a time: a swap takes 6 samples (chunk), so 60 samples were 10 groups (MDE 2-4%) against 48-52 pairs of a resident run
DECODE_PAIRS_ALT = 180
# one arm resident at a time: every swap is a model load (and the larger decode cap needs the time)
BUDGET_ALTERNATING_S = 3000.0
# the 2048-token checkpoint grid: a prefix shorter than 2 grid steps is not reusable (identity.LONG_PREFIX, 240 facts, is about 3.4k tokens)
PREFIX_MIN_TOKENS = 3072
# a time metric whose median moved by less than this is timer granularity, never a regression
ABS_FLOOR_MS = 0.5
# A warm TTFT is a few tens of ms (27B at 8K: 13 ms server total, 6-8 ms of it the CPU-side cache lookup, 3-7 ms wait_first), so a percent interval
# is dominated by process / machine level noise: the b42 shared-nonce A/As of the same commit on both arms had warm@8k levels moving 17 -> 27 ms and one arm
# 7 ms above the other for ten blocks (MDE 34 % = 7.8 ms), warm@1k +-0.5 ms. A warm cell therefore also judges against this absolute floor: a median move
# is a verdict only through the percent rule; an interval whose half-width is under it is `ok` (it cannot show more than level noise), never inconclusive.
WARM_FLOOR_MS = 8.0
COUNT_PROMPT = "Count upward from 1, writing each number followed by a space, and keep counting without stopping."
HEADERS = {
    "ttft_ms": "x-yunshu-ttft-ms",
    "decode_tps": "x-yunshu-decode-tps",
    "cached": "x-yunshu-cached-tokens",
}
DEFAULT_TOKENS = (
    1024,
    8192,
    # the TTFT sizes when --ctx is not given (the old 70 and 560 facts at about 14.6 tokens each)
)
# the long cell every default speed plan carries (long-requests-first): `ab --short` drops it and the verdict says "short-only"
LONG_DEFAULT_TOKENS = 32768
TTFT_KINDS = ("ttft_cold", "ttft_warm", "ttft_prefix")
# decode tokens/s of one stream from a warm prompt of ``size`` tokens (decode at 32K context)
DECODE_CTX_KIND = "decode_ctx"
# tag = the number of simultaneous streams: warm prompts of ``size`` tokens decoding together, per-stream tokens/s
CONC_KIND = "conc_decode"
# decode under concurrency does not need a cold 32K prefill per sample (190 s, ten pairs would be an hour): the prompts are warm, the streams really overlap
CONC_SIZE = 8192
CONC_STREAMS = (1, 2)
# a bare notes prompt is answered in ~28 tokens, and Qwen3-Omni-Instruct answered even "write a long story" over 32K of notes in 1-3 tokens: the stream must run the whole decode window, and it must do so by its own
# length. The engine's min_tokens would force it, but a request with min_tokens runs its row un-pipelined ("row not pipelined: processors", 0 pipelined steps): a rate measured there is not what a user gets.
# A numbered list of 150 items, each a sentence of its own, is about 5000 tokens of natural reply.
CONC_ASK = "\nWrite a numbered list of 150 items. Item k restates the k-th note above in one full sentence and adds one new related detail. Do not stop before item 150."
# of the shorter stream's wall time the streams must have run together (else the sample measured two solo runs)
CONC_MIN_OVERLAP = 0.5
# a prompt this long is a long-context workload: a cold prefill is minutes (27B 128K: 189 s), so pair counts and chunks shrink
LONG_TOKENS = 32768
# the decision floor of a long workload (a prefill is near-deterministic; ten pairs of 128K would be an hour)
LONG_MIN_PAIRS = 4
LONG_MAX_PAIRS = 5
LONG_CHUNK = (
    2  # blocks per arm residency when only one arm fits (each swap is a model load)
)
# a request in flight emits a heartbeat this often (one mechanism for every long request: gpuq's stall clock, the events file)
HEARTBEAT_S = 30.0
TIMEOUT_BASE_S = 300.0
# about 8x the measured 27B cold prefill (1.5 ms/token), so a slow machine is not a timeout but a hang is
TIMEOUT_S_PER_TOKEN = 0.012
PREFILL_S_PER_TOKEN = (
    0.0015  # measured 27B cold prefill (189 s at 128K): sizes the budget of a long run
)
# one decode_ctx sample on a warm long prompt (160 tokens at 10-30 tok/s plus the warm-up repeat)
DECODE_CTX_S = 30.0
LOAD_S = 300.0  # one server start (a 27B load plus warm-up)


# decode speed depends on the text (speculative acceptance differs between prose, code and Chinese): one decode workload per kind
PROMPTS = {
    "prose_new": "Write an original story of at least 500 words about an astronomer finding a mysterious clock. Continue until the story is complete.",
    "code_new": "Write a complete Python implementation of a tiny chess move validator with examples and tests, at least 300 tokens long.",
    "zh_new": "請用中文創作一篇至少五百字的原創故事，描述一位修鐘師發現奇異的森林，寫到故事完整結束。",
    "prose": "Write a long, detailed essay about the history of the printing press and its effect on science. Do not stop early.",
    "code": "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. Do not stop early.",
    "zh": "请写一篇关于中国古代四大发明及其对世界影响的长文，内容详细，不要提前结束。",
}


@dataclass(frozen=True)
class Workload:
    """One thing measured: ``kind`` ttft_cold (fresh prompt), ttft_warm (a repeated prompt: whole prefix cached), ttft_prefix (a cached
    prefix plus a fresh tail), decode (one long generation); ``size`` is the TTFT prompt's token target, the metric name is that target
    (``ttft_cold@32k``) and the Sampler fits the notes to it with the served tokenizer (the real count is in the row's ``prompt_tokens``)."""

    kind: str
    size: int = 0
    max_pairs: int = 60
    tag: str = ""  # decode: a key of PROMPTS
    # 0: the default rule (``min_n``); a number: this many pairs before a decision (``--long-pairs``: the public bar's 10 on a long cell)
    min_pairs: int = 0

    @property
    def name(self) -> str:
        if self.tag:
            return f"{self.kind}:{self.tag}"
        if self.size and self.kind in (*TTFT_KINDS, DECODE_CTX_KIND):
            return f"{self.kind}@{tokensize.fmt_tokens(self.size)}"
        return f"{self.kind}@{self.size}" if self.size else self.kind

    @property
    def is_agentic(self) -> bool:
        return self.kind in ("agentic_cold", "agentic_warm")

    @property
    def metric(self) -> str:
        return (
            "decode_tps"
            if self.kind in ("decode", CONC_KIND, DECODE_CTX_KIND)
            else "ttft_ms"
        )

    @property
    def higher_is_better(self) -> bool:
        return self.kind in ("decode", CONC_KIND, DECODE_CTX_KIND)


# a directory of recorded agent request bodies (Chat Completions JSON), e.g. from agentbench
AGENT_BODIES_ENV = "VERIFY_AGENT_BODIES"


def agent_bodies(directory: str | os.PathLike | None = None) -> dict[str, dict]:
    """``{stem: body}`` of the ``*.json`` bodies under ``directory`` (default: $VERIFY_AGENT_BODIES); empty when there are none."""
    d = directory or os.environ.get(AGENT_BODIES_ENV)
    if not d or not os.path.isdir(d):
        return {}
    out = {}
    for name in sorted(os.listdir(d)):
        if name.endswith(".json"):
            body = json.loads(
                pathlib.Path(os.path.join(d, name)).read_text(encoding="utf-8")
            )
            if isinstance(body, dict) and body.get("messages"):
                out[name[: -len(".json")]] = body
    return out


def is_long(size: int) -> bool:
    return size >= LONG_TOKENS


def request_timeout_s(tokens: int) -> float:
    """The client timeout of one request, sized from its prompt tokens (a fixed 600 s was too short for a slow 128K prefill and absurd for 1K)."""
    return TIMEOUT_BASE_S + max(0, tokens) * TIMEOUT_S_PER_TOKEN


def ttft_cell_est_s(tokens: Iterable[int], max_reps: int = 5) -> float:
    """Wall time of the ``ttft`` cell at these token targets: up to ``max_reps`` cold prefills, the warm-up and the warm reps per size. The cell's
    fixed est_s (600 s) fits 32K only; at 128K a 27B cold prefill alone is 189 s and the job timeout derived from it killed the run."""
    return sum((max_reps + 2) * t * PREFILL_S_PER_TOKEN + 30.0 for t in tokens)


def min_n(w: Workload, group: int = 1) -> int:
    """Pairs (or arm swaps, when ``group`` > 1) before a decision."""
    if w.min_pairs:
        return -(-w.min_pairs // group)
    if is_long(w.size):
        return LONG_MIN_PAIRS if group == 1 else 2
    return MIN_PAIRS if group == 1 else MIN_GROUPS


WARM_KINDS = frozenset(
    {"ttft_warm", "ttft_prefix", CONC_KIND, DECODE_CTX_KIND, "agentic_warm"}
)  # cells that need the prefix cache to hold a warm prompt


STOPS_AFTER_LONG_PROMPT_WHY = "the model ends its reply after 4-5 tokens behind a ~30K prompt on every engine (catalog trait stops_after_long_prompt): no decode rate at long context can be measured"


def split_long_decode(
    workloads: list[dict], traits: Iterable[str]
) -> tuple[list[dict], dict[str, str]]:
    """``(kept, {cell: reason})``: the decode-at-context cells of a model with the ``stops_after_long_prompt`` trait are not applicable (the cell would end INFRA "too few tokens" every time)."""
    if "stops_after_long_prompt" not in set(traits):
        return workloads, {}
    kept = [w for w in workloads if w.get("kind") != DECODE_CTX_KIND]
    return kept, {
        Workload(**w).name: STOPS_AFTER_LONG_PROMPT_WHY
        for w in workloads
        if w.get("kind") == DECODE_CTX_KIND
    }


def split_warm(
    workloads: list[dict], reason: str | None
) -> tuple[list[dict], dict[str, str]]:
    """``(runnable, not_applicable)`` for a model whose prefix cache cannot hold a warm prompt (catalog ``apc_warm_na``): the warm cells are dropped at
    plan time with the reason instead of failing a GPU job on ``cached_tokens=0``. A model without the declaration keeps every cell (a cache that
    stops holding prompts there is a regression and fails closed)."""
    if not reason:
        return list(workloads), {}
    keep = [w for w in workloads if w.get("kind") not in WARM_KINDS]
    names = {
        Workload(**w).name: reason for w in workloads if w.get("kind") in WARM_KINDS
    }
    return keep, names


KNOWN_KINDS = frozenset(
    {"decode", CONC_KIND, DECODE_CTX_KIND, *TTFT_KINDS, "agentic_cold", "agentic_warm"}
)


def check_workloads(workloads: Iterable[dict]) -> None:
    """ValueError naming the first workload kind this tool does not run: a spec written by a newer planner must be refused before a model loads."""
    for w in workloads:
        if w.get("kind") not in KNOWN_KINDS:
            raise ValueError(
                f"unknown workload kind {w.get('kind')!r}: the harness is older than the planner that wrote this spec"
            )


def fit_sizes(
    sizes: list[int], window: int | None, gen: int = 160, margin: int = 512
) -> tuple[list[int], list[int]]:
    """``(kept, dropped)`` of the TTFT / decode-at-context / prefix + tail sizes for a model window: a size fits when the prompt, its generation and the margin do.
    The smallest size is always kept; an unknown window drops nothing."""
    if not window:
        return list(sizes), []
    kept = [s for s in sizes if s + gen + margin <= window]
    if not kept and sizes:
        kept = [min(sizes)]
    return kept, [s for s in sizes if s not in kept]


# samples per cell per arm in one residency of the many-residencies profile
RESIDENCY_BLOCK = 8
# fewest residencies the profile plans (an even count: the load order alternates)
RESIDENCY_MIN = 8
RESIDENCY_MAX = 80
RESIDENCY_BUDGET_CAP_S = 3600.0  # the profile's default budget: an hour
# percent: the sd of the residency-pair deltas of Qwen3-Omni (27B: 0.5, the streamed giants not measured)
RESIDENCY_PRIOR_SIGMA = 8.0
RESIDENCY_LOAD_S = 40.0  # restart of both arms when the model has no history


def history_residency_sigma(ab_root: Path, model_id: str) -> dict[str, dict]:
    """Per workload the sd (percent) of the residency-pair deltas (candidate over base, median of one residency's samples) over the model's earlier resident speed
    runs, with the number of residencies: the process-to-process variance that a count of samples cannot average away. Only runs with at least four residencies
    count (the cluster estimator's unit)."""
    deltas: dict[str, list[float]] = {}
    for d in (
        sorted(Path(ab_root).glob("*/verdict.json")) if Path(ab_root).is_dir() else []
    ):
        try:
            if json.loads(d.read_text()).get("model") != model_id:
                continue
        except (OSError, ValueError):
            continue
        for f in d.parent.glob("speed.pairs*.events.jsonl"):
            try:
                evs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            except (OSError, ValueError):
                continue
            if any(e.get("t") == "plan" and int(e.get("chunk") or 1) > 1 for e in evs):
                continue  # alternating runs have no residency field
            per: dict[str, dict[int, tuple[list[float], list[float]]]] = {}
            for e in evs:
                if e.get("t") == "pair" and e.get("base") and e.get("cand"):
                    bc = per.setdefault(e["workload"], {}).setdefault(
                        int(e.get("residency") or 0), ([], [])
                    )
                    bc[0].append(float(e["base"]))
                    bc[1].append(float(e["cand"]))
            for w, by in per.items():
                good = [
                    (statistics.median(c) / statistics.median(b) - 1.0) * 100.0
                    for b, c in by.values()
                    if len(b) >= 3
                ]
                if len(good) >= 4:
                    deltas.setdefault(w, []).extend(good)
    return {
        w: {"sigma_pct": statistics.stdev(v), "n": len(v)}
        for w, v in deltas.items()
        if len(v) >= 4
    }


def residency_plan(
    history: dict[str, dict],
    sigma: dict[str, dict],
    tol_pct: float,
    *,
    allow_underpowered: bool = False,
    sizes: list[int] | None = None,
) -> dict:
    """The many-residencies profile for a model whose speed level differs from one server process to the next (Qwen3-Omni: residency medians 78.6-93.6 tok/s on one
    tree, pair deltas -16..+17%, sd about 8% against 0.5% for the 27B): the interval counts PROCESSES, so the only lever is the number of residencies. Both arms
    restart every residency (the load order alternates), ``RESIDENCY_BLOCK`` samples of each cell per arm in between; the half width is t(R-1) * sd / sqrt(R). ``residencies``
    is the smallest even count within the tolerance; when that needs more than ``RESIDENCY_BUDGET_CAP_S`` the plan is ``underpowered`` (refused unless
    ``allow_underpowered``, then the count the cap affords) and the plan line states the MDE it can reach. Returns the workloads, residencies, budget, MDE and line."""
    sizes = sizes or [8192]
    cells = [("decode", "prose", 0), ("decode", "code", 0)] + [
        ("ttft_warm", "", s) for s in sizes if s < LONG_TOKENS
    ]
    k = RESIDENCY_BLOCK
    load_s = (history.get("_load_s") or {}).get("wall_s", RESIDENCY_LOAD_S)
    info = []
    prior = []
    for kind, tag, size in cells:
        w = Workload(kind, size, 1, tag=tag)
        h = history.get(w.name)
        wall = h["wall_s"] if h else (1.5 if kind == "decode" else 1.0)
        sg = (sigma.get(w.name) or {}).get("sigma_pct")
        if sg is None:
            sg = RESIDENCY_PRIOR_SIGMA if kind == "decode" else 1.0
            prior.append(w.name)
        info.append((w, wall, sg))

    def per_residency() -> float:
        return cast(float, 2 * load_s + 2 * k * sum(wall for _, wall, _ in info))

    def mde(r: int, sg: float) -> float:
        return t_crit(CONF, r - 1) * sg / math.sqrt(r)

    def worst(r: int) -> float:
        return max(mde(r, sg) for _, _, sg in info)

    cap_r = max(
        RESIDENCY_MIN,
        min(
            RESIDENCY_MAX,
            int(RESIDENCY_BUDGET_CAP_S / (1.2 * per_residency())) // 2 * 2,
        ),
    )
    need = next(
        (r for r in range(RESIDENCY_MIN, RESIDENCY_MAX + 1, 2) if worst(r) <= tol_pct),
        None,
    )
    underpowered = need is None or need > cap_r
    residencies = cap_r if underpowered else cast(int, need)
    budget = round(1.2 * residencies * per_residency() + 120)
    mdes = {w.name: round(mde(residencies, sg), 2) for w, _, sg in info}
    line = (
        f"many-residencies profile: cells {', '.join(w.name for w, _, _ in info)}; {residencies} residencies (both arms restarted each, {k} samples/cell/arm), budget {budget / 60:.0f} min; "
        + "expected MDE "
        + ", ".join(f"{n} +-{m:.1f}%" for n, m in mdes.items())
        + f" (tolerance {tol_pct:g}%"
        + (
            f"; NOT reachable within {RESIDENCY_BUDGET_CAP_S / 3600:g} h: underpowered"
            if underpowered
            else ""
        )
        + (
            f"; no history for {', '.join(prior)}: prior process sigma {RESIDENCY_PRIOR_SIGMA:g}%"
            if prior
            else "; process sigma from the model's own earlier runs"
        )
        + ")"
    )
    return {
        "workloads": [
            Workload(w.kind, w.size, residencies * k, tag=w.tag).__dict__
            for w, _, _ in info
        ],
        "residencies": residencies,
        "budget_s": budget,
        "expected_mde": mdes,
        "underpowered": underpowered,
        "refused": underpowered and not allow_underpowered,
        "line": line,
    }


# samples per cell per arm in one residency block of the streamed profile
STREAM_BLOCK = 8
# groups (a base block and a cand block each) of a run that accepts its MDE (--allow-underpowered)
STREAM_GROUPS_RUN = 6
STREAM_MIN_GROUPS = 4
STREAM_MAX_GROUPS = 16
STREAM_BUDGET_CAP_S = 7200.0  # the longest job the profile plans (two hours)
# (seconds per sample, CV %) when the model has no history: measured GLM-5.3, the slower of the two
STREAM_PRIOR = {"decode": (24.0, 7.0), "ttft": (21.0, 3.0)}
STREAM_PRIOR_LOAD_S = 45.0
# groups: a cold TTFT cell (CV about 2%) is decided early and drops out
STREAM_TTFT_DECIDES_AFTER = 2


def history_costs(ab_root: Path, model_id: str) -> dict[str, dict]:
    """What the model's earlier speed jobs measured, from their events, per workload: ``wall_s`` (median seconds one sample took), ``cv_pct`` (the median CV
    of the base arm's samples WITHIN a residency block: pooling blocks of different runs mixed builds and gave CVs of 17-20%) and ``sigma_g_pct`` (the spread
    of the block deltas, candidate over base: the noise of one group, which includes the drift between residencies), plus the median model load time under
    ``"_load_s"``. ``sigma_g_pct`` comes only from streamed-profile runs (chunk == STREAM_BLOCK). {} when there is no history. The streamed plan sizes its budget and states its MDE from this."""
    cvs: dict[str, list[float]] = {}
    walls: dict[str, list[float]] = {}
    deltas: dict[str, list[float]] = {}
    loads: list[float] = []
    for d in (
        sorted(Path(ab_root).glob("*/verdict.json")) if Path(ab_root).is_dir() else []
    ):
        try:
            if json.loads(d.read_text()).get("model") != model_id:
                continue
        except (OSError, ValueError):
            continue
        for f in d.parent.glob("speed.pairs*.events.jsonl"):
            try:
                evs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            except (OSError, ValueError):
                continue
            chunk = next(
                (
                    int(e["chunk"])
                    for e in evs
                    if e.get("t") == "plan" and e.get("chunk")
                ),
                1,
            )
            per: dict[str, list[dict]] = {}
            for e in evs:
                if (
                    e.get("t") == "pair"
                    and e.get("base") is not None
                    and e.get("cand") is not None
                    and e.get("wall_base_ms")
                ):
                    per.setdefault(e["workload"], []).append(e)
                elif e.get("t") == "arm" and e.get("load_s"):
                    loads.append(float(e["load_s"]))
            for w, rows in per.items():
                walls.setdefault(w, []).extend(
                    float(r["wall_base_ms"]) / 1000.0 for r in rows
                )
                # blocks of ``chunk`` consecutive samples are one residency
                if chunk > 1:
                    for i in range(0, len(rows) - chunk + 1, chunk):
                        blk = rows[i : i + chunk]
                        b = [float(r["base"]) for r in blk]
                        c = [float(r["cand"]) for r in blk]
                        if statistics.mean(b) > 0 and len(b) >= 3:
                            cvs.setdefault(w, []).append(
                                100.0 * statistics.pstdev(b) / statistics.mean(b)
                            )
                            # only the streamed profile's own blocks (ABBA, the first-loaded arm's cold start cancels): the single-swap runs before it
                            if chunk == STREAM_BLOCK:
                                # read +7-9% in the first block of every job, a bias the alternating order removes, not a spread to plan for
                                deltas.setdefault(w, []).append(
                                    100.0
                                    * (
                                        statistics.median(c) / statistics.median(b)
                                        - 1.0
                                    )
                                )
    out: dict[str, dict] = {}
    for w, c in cvs.items():
        out[w] = {
            "wall_s": statistics.median(walls[w]),
            "cv_pct": statistics.median(c),
            "n": len(c) * chunk,
        }
        if len(deltas.get(w, [])) >= 5:  # a few block deltas are no spread estimate
            out[w]["sigma_g_pct"] = statistics.stdev(deltas[w])
    if loads:
        out["_load_s"] = {
            "wall_s": statistics.median(loads),
            "cv_pct": 0.0,
            "n": len(loads),
        }
    return out


def mde_pct(cv_pct: float, n_per_arm: int) -> float:
    """The half width (percent) of a 95% interval on a difference of two arms' means from ``n_per_arm`` samples each of coefficient of variation ``cv_pct``."""
    return cast(float, 1.96 * cv_pct * (2.0 / max(1, n_per_arm)) ** 0.5)


def streamed_plan(
    history: dict[str, dict],
    tol_pct: float,
    sizes: list[int],
    *,
    allow_underpowered: bool = False,
) -> dict:
    """The streamed-giant profile (a 100+ GB expert-streamed checkpoint: one sample is 15-45 s, one arm swap about 40 s; the generic protocol fitted ONE group in
    its 1800 s budget and ended every cell 'time budget' after 1 pair). Cells: decode prose and code (code is where draft acceptance differs most) and the cold
    1K TTFT; zh and cold 8K only through ``--ctx``. Blocks of ``STREAM_BLOCK`` samples per cell per arm, one load per arm per block, the arm order alternating
    (A B | B A: the resident arm stays resident), cells that decided drop out. ``groups`` is the smallest count whose expected MDE is within the tolerance;
    when that needs more than ``STREAM_BUDGET_CAP_S`` the plan is ``underpowered``: refused unless ``allow_underpowered``, then ``STREAM_GROUPS_RUN`` groups
    and the plan line states the MDE it can reach. Returns workloads (dicts), chunk, budget_s, groups, per-cell expected MDE at that count and the line."""
    cells = [("decode", "prose", 0), ("decode", "code", 0)] + [
        ("ttft_cold", "", s) for s in sizes if s < LONG_TOKENS
    ]
    prior_from = []
    info = []
    for kind, tag, size in cells:
        w = Workload(kind, size, 1, tag=tag)
        h = history.get(w.name)
        wall, cv = (
            (h["wall_s"], h["cv_pct"])
            if h
            else STREAM_PRIOR["decode" if kind == "decode" else "ttft"]
        )
        if not h:
            prior_from.append(w.name)
        info.append((w, wall, max(cv, 0.5), (h or {}).get("sigma_g_pct")))
    load_s = (history.get("_load_s") or {}).get("wall_s", STREAM_PRIOR_LOAD_S)
    k = STREAM_BLOCK

    def cost(groups: int) -> float:
        total = 0.0
        for g in range(groups):
            alive = [
                wall
                for w, wall, _, _ in info
                if w.kind == "decode" or g < STREAM_TTFT_DECIDES_AFTER
            ]
            total += 2 * k * sum(alive) + 2 * load_s
        return total

    def cell_mde(cv: float, sg: float | None, groups: int) -> float:
        """The larger of the sampling noise (CV over the samples of one arm) and, when the history has block deltas, the group noise over the groups (it holds the drift
        between residencies, which more samples per block do not average away)."""
        m = mde_pct(cv, groups * k)
        return max(m, 1.96 * sg / groups**0.5) if sg else m

    def worst(groups: int) -> float:
        return max(
            cell_mde(cv, sg, groups) for w, _, cv, sg in info if w.kind == "decode"
        )

    need = next(
        (
            g
            for g in range(STREAM_MIN_GROUPS, STREAM_MAX_GROUPS + 1)
            if worst(g) <= tol_pct
        ),
        None,
    )
    capped = need is not None and 1.25 * cost(need) + 120 <= STREAM_BUDGET_CAP_S
    underpowered = not capped
    groups = cast(int, need) if capped else STREAM_GROUPS_RUN
    budget = min(STREAM_BUDGET_CAP_S, 1.25 * cost(groups) + 120)
    mdes = {w.name: round(cell_mde(cv, sg, groups), 2) for w, _, cv, sg in info}
    line = (
        f"streamed profile: cells {', '.join(w.name for w, _, _, _ in info)}; {k} samples/block, {groups} groups, budget {budget / 60:.0f} min; "
        + "expected MDE "
        + ", ".join(f"{n} +-{m:.1f}%" for n, m in mdes.items())
        + f" (tolerance {tol_pct:g}%"
        + (
            f"; NOT reachable within {STREAM_BUDGET_CAP_S / 3600:g} h: underpowered"
            if underpowered
            else ""
        )
        + (
            f"; no history for {', '.join(prior_from)}: prior sigma"
            if prior_from
            else "; sigma from the model's own earlier runs"
        )
        + ")"
    )
    return {
        "workloads": [
            Workload(w.kind, w.size, groups * k, tag=w.tag).__dict__
            for w, _, _, _ in info
        ],
        "chunk": k,
        "groups": groups,
        "budget_s": round(budget),
        "expected_mde": mdes,
        "underpowered": underpowered,
        "refused": underpowered and not allow_underpowered,
        "line": line,
    }


def short_only(sizes: Iterable[int]) -> bool:
    """True when a speed plan has no long (32K+) cell: its verdict says nothing about long contexts and is labelled so."""
    return not any(is_long(s) for s in sizes)


def plan_long(sizes: Iterable[int], resident: bool, pairs: int = 0) -> dict:
    """Budget and chunk of a run whose ``--ctx`` has a long target: enough for ``LONG_MIN_PAIRS`` blocks of every workload on both arms
    (cold prefill twice per pair: the sample and its warm-up) plus the loads; ``pairs`` replaces ``LONG_MIN_PAIRS`` (``--long-pairs``).
    Empty when no target is long."""
    big = [s for s in sizes if is_long(s)]
    if not big:
        return {}
    n = pairs or LONG_MIN_PAIRS
    per_block = sum(2 * 2 * s * PREFILL_S_PER_TOKEN for s in big) + sum(
        DECODE_CTX_S for _ in big
    )  # the decode_ctx cell: one decode window per pair on a warm prompt
    loads = 2 if resident else 2 * n // LONG_CHUNK
    return {
        "budget_s": round(n * per_block * 1.25 + loads * LOAD_S),
        "chunk": LONG_CHUNK,
        "block_s": round(per_block),
    }


class _Beat:
    emit: Callable[[dict], None] | None = None
    deadline: float | None = (
        # time.monotonic() at which the queue's job timeout stops the worker (minus DEADLINE_MARGIN_S)
        None
    )


# the worker ends itself this long before gpuq would (a clean exit with its partial pairs, not a SIGINT on a socket)
DEADLINE_MARGIN_S = 45.0


class DeadlineExceeded(Exception):  # noqa: N818
    """The job's own deadline passed while a request was in flight or about to start (not a verdict on the product)."""


def set_deadline(job_s: float | None) -> None:
    """The worker's deadline: ``job_s`` seconds from now minus the margin; None clears it."""
    _Beat.deadline = (
        None if not job_s else time.monotonic() + float(job_s) - DEADLINE_MARGIN_S
    )


def deadline_hit() -> bool:
    return _Beat.deadline is not None and time.monotonic() >= _Beat.deadline - 1.0


def capped_timeout(timeout: float) -> float:
    """``timeout`` limited to the time left before the deadline: a 128K request on a swapping machine (client timeout 1.8e3 s, job 1.68e3 s)
    otherwise outlives the job and is killed by gpuq mid-recv with no record. DeadlineExceeded when nothing is left."""
    if _Beat.deadline is None:
        return timeout
    left = _Beat.deadline - time.monotonic()
    if left <= 1.0:
        raise DeadlineExceeded("the job's deadline passed before the next request")
    return min(timeout, left)


def set_heartbeat(emit: Callable[[dict], None] | None) -> None:
    _Beat.emit = emit


class beating:
    """Context manager: while a request is in flight, emit ``{"t": "hb", "what", "elapsed_s"}`` every ``HEARTBEAT_S`` (VF-HB1). A worker that
    prints only per finished pair is silent for the length of a cold 128K prefill and gets stopped as stalled."""

    def __init__(self, what: str, every: float | None = None):
        self.what, self.every, self._stop, self._t = (
            what,
            HEARTBEAT_S if every is None else every,
            threading.Event(),
            None,
        )

    def __enter__(self):
        emit, t0 = _Beat.emit, time.monotonic()
        if emit is None:
            return self

        def loop():
            while not self._stop.wait(self.every):
                emit(
                    {
                        "t": "hb",
                        "what": self.what,
                        "elapsed_s": round(time.monotonic() - t0, 1),
                    }
                )

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=2)
        return False


def ctx_sizes(ctx: str | None, short: bool = False) -> list[int]:
    """The TTFT token targets of ``--ctx`` (``1024,8192``), or the defaults: 1K, 8K and the long cell (32K) unless ``short``. ValueError on a
    non-integer, a target under 64 tokens, or two targets with one metric label (``1000,1024`` would share ``1k``)."""
    if not ctx:
        return list(DEFAULT_TOKENS) if short else [*DEFAULT_TOKENS, LONG_DEFAULT_TOKENS]
    out = [int(x) for x in ctx.split(",")]
    if any(x < 64 for x in out):
        raise ValueError(f"--ctx targets must be at least 64 tokens: {ctx!r}")
    labels = [tokensize.fmt_tokens(x) for x in out]
    if len(set(labels)) != len(labels):
        raise ValueError(
            f"--ctx targets share a metric label ({', '.join(labels)}): use targets that differ by more than rounding"
        )
    return out


def count_tokens(client, model: str, text: str) -> int:
    """The served model's own count of one user turn (``/v1/messages/count_tokens``)."""
    r = client.post(
        "/v1/messages/count_tokens",
        json={"model": model, "messages": [{"role": "user", "content": text}]},
        timeout=600,
    )
    if r.status_code != 200:
        raise RuntimeError(
            f"POST /v1/messages/count_tokens -> {r.status_code}: {r.text[:200]}"
        )
    return int(r.json()["input_tokens"])


class CacheMissError(RuntimeError):
    """A cell's warm-cache precondition failed (the repeated prompt reported cached_tokens=0, the prefix plus a fresh tail hit nothing). Decided per
    arm: both arms miss = the cell is not applicable to this model (a protocol limit; the other cells decide the verdict), only the candidate misses =
    a regression (the cache stopped holding prompts), only the base misses = a note. 576 GPU-min in 3 days ended INCONCLUSIVE on this."""


class NotApplicableError(RuntimeError):
    """A cell the model cannot measure by its own design, not a failed measurement (a prefix cell on a family whose prefix cache restores only
    at coarse checkpoints: the fresh tail is thousands of tokens, never one 64-token piece). The cell is listed in the verdict as not applicable
    and does not make the run INCONCLUSIVE."""


class InfraSample(RuntimeError):  # noqa: N818
    """A sample the tool cannot judge for reasons outside the change under test: its cell is INFRA, never a verdict."""


class NotPipelined(InfraSample):
    """A decode sample whose row ran un-pipelined on a model that pipelines plain rows: the engaged path is not the one users get, so the number is void."""


class TooFewTokens(InfraSample):
    """A decode sample the MODEL ended early (Qwen3-Omni answers a ~30K prompt in 4-5 tokens on every engine): "too few tokens: model stopped", not a measurement."""


# every Sampler's (arm, counts) of this worker: the result event sums them per arm
PIPE_STATS: list[tuple[str, dict]] = []


def pipe_summary() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for arm, st in PIPE_STATS:
        o = out.setdefault(
            arm,
            {
                "samples": 0,
                "pipelined_steps": 0,
                "decode_steps": 0,
                "zero_pipelined": 0,
            },
        )
        for k, v in st.items():
            o[k] += v
    return out


PLAIN_ROW = re.compile(r"Round driver engaged without drafting")
IDLE_LINE = re.compile(r"round driver idle: (\d+) decode steps \((\d+) pipelined\)")
# a burst shorter than this has no steady state to pipeline (the first step of every burst is never ahead)
PIPE_MIN_STEPS = 8
# the driver logs when it goes idle, which can be just after the response returned
PIPE_LOG_WAIT_S = 3.0
# a row that drafts runs rounds, not plain pipelined steps
NOT_PIPELINED_TRAITS = frozenset({"mtp_weights", "dflash", "draft_lm_host"})


def pipelinable(entry: dict | None) -> bool:
    """A plain decode row (no drafter declared by the catalog entry) queues the next step before reading the last one; zero pipelined steps on such a model is a wrong path."""
    e = entry or {}
    return (
        bool(e)
        and not e.get("drafter")
        and not (NOT_PIPELINED_TRAITS & set(e.get("traits", ())))
    )


def idle_steps(log_text: str) -> list[tuple[int, int]]:
    """[(decode steps, pipelined steps)] of every "round driver idle" line, in order."""
    return [(int(a), int(b)) for a, b in IDLE_LINE.findall(log_text)]


# the engine prefills a tail in 64-token pieces: each piece is one pass over the weights (27B: +50 ms)
PIECE_TOKENS = 64
# tokens left under a prefix cell's target for the warm prompt's own header and the tail
PREFIX_TAIL_MARGIN = 32
TAIL_WORDS = ("alpha", "bravo", "cedar", "delta", "ember", "frost", "grove", "haven", "ivory", "jolly", "karma", "lemon", "mango", "noble", "ocean", "piano")  # fmt: skip


def prefix_tail(nonce: str, used: set[int] | None = None) -> str:
    """The fresh tail of a ttft_prefix sample: three common words picked from the nonce (4096 tails), so its token count does not vary with the nonce
    (a hex nonce tokenized to 5-9 tokens and pushed half the prompts past the next 64-token piece). used is the tails this server has already been sent: a tail it has seen is an exact
    cache hit (20-34 ms against 116 ms), not a fresh one. The old tail had 256 variants, so 241 pairs repeated some and fv2-aa-27b-1205 ttft_prefix@8k was bimodal and undecidable at its cap.
    A server that is asked for a tail it has seen gets the next unused one (both arms see the same nonces, so they step alike)."""
    h = int.from_bytes(nonce.encode()[-8:].ljust(8, b"0"), "big")
    idx = h % 4096
    if used is not None:
        for step in range(4096):
            idx = (h + step) % 4096
            if idx not in used:
                break
        used.add(idx)
    return (
        " Tail " + " ".join(TAIL_WORDS[(idx >> (4 * i)) % 16] for i in range(3)) + "."
    )


def fit_targets(
    workloads: Iterable[Workload],
    count: Callable[[str], int],
    tail_margin: int = 0,
) -> dict[int, tuple[int, int]]:
    """target tokens -> (n_facts, tokens): each distinct TTFT target's notes fitted with ``count`` (the served tokenizer). A size a
    ttft_prefix cell uses is fitted ``tail_margin`` tokens lower, so the warm prompt plus its tail stays inside one 64-token piece."""
    prefix_sizes = {w.size for w in workloads if w.kind == "ttft_prefix"}
    fitted: dict[int, tuple[int, int]] = {}
    for w in workloads:
        if (
            w.kind in (*TTFT_KINDS, CONC_KIND, DECODE_CTX_KIND)
            and w.size
            and w.size not in fitted
        ):
            margin = tail_margin if w.size in prefix_sizes else 0
            n, _, toks = tokensize.fit(w.size - margin, count, notes_text)
            fitted[w.size] = (n, toks)
    return fitted


# One arm resident at a time (a model that cannot be held twice): a short warm-cache TTFT (25 to 150 ms) is a request right after a load, and its
# time climbs with the repeat index in BOTH arms (Flash-Next A/A: 60 -> 270 ms inside one residency, 35 ms flat once the machine settles), so
# the per-residency delta is 100 to 250 % IQR (median MDE 6 %, drift verdict in 4 of 62 cells). No sample count fixes a non-stationary
# level that differs between the arms' residencies. The cell is excluded (listed in verdict.json); the engine counters in the probe stage
# and the dispatch-trace gate carry the warm-path signal for such models. A long warm cell (a prefill-sized request) is kept.
SWAP_EXCLUDED = ("ttft_warm",)
SWAP_EXCLUDED_WHY = "non-stationary after a load (rises with the repeat index in both arms), not measurable with one arm resident"


def conc_workloads(
    size: int = CONC_SIZE, max_pairs: int = 40, streams: Iterable[int] = CONC_STREAMS
) -> list[Workload]:
    """The conc stage: one stream (the reference) and N simultaneous streams, each decoding from a warm ``size``-token prompt."""
    return [Workload(CONC_KIND, size, max_pairs, tag=str(n)) for n in streams]


def overlap_fraction(spans: list[tuple[float, float]]) -> float:
    """How much of the shortest span all spans share (1 = all ran together, 0 = one after the other)."""
    start, end = max(a for a, _ in spans), min(b for _, b in spans)
    shortest = min(b - a for a, b in spans)
    return max(0.0, end - start) / shortest if shortest > 0 else 0.0


def default_workloads(
    sizes: Iterable[int] = DEFAULT_TOKENS,
    decode_pairs: int = 60,
    bodies: Iterable[str] = (),
    resident: bool = True,
    long_pairs: int = 0,
) -> list[Workload]:
    """``long_pairs`` > 0: every long cell (32K+) takes exactly that many pairs (the public bar is 10), not the 4-5 of a developer run."""
    out = [Workload("decode", 0, decode_pairs, tag=t) for t in PROMPTS]
    for n in sizes:
        lp = long_pairs if is_long(n) else 0
        cap = (max(LONG_MAX_PAIRS, lp)) if is_long(n) else 0
        if is_long(
            n
            # decode speed behind a long context: a cold 32K prefill is not needed per sample (the prompt is warm)
        ):
            out.append(Workload(DECODE_CTX_KIND, n, cap, min_pairs=lp))
        if resident or is_long(n):  # see SWAP_EXCLUDED
            out.append(
                Workload("ttft_warm", n, max(WARM_LONG_MAX_PAIRS, lp), min_pairs=lp)
            )
        if (
            n >= PREFIX_MIN_TOKENS
            # a hybrid model snapshots every 2048 tokens: a shorter prefix is not reusable with a new tail
        ):
            # a cached prefix plus a tail is ~0.2 s at 32K: capped like the warm cell, not like the cold prefill
            out.append(
                Workload(
                    "ttft_prefix",
                    n,
                    max(WARM_LONG_MAX_PAIRS, lp) if is_long(n) else PREFIX_MAX_PAIRS,
                    min_pairs=lp,
                )
            )
        out.append(
            Workload("ttft_cold", n, cap or (12 if n <= 2048 else 8), min_pairs=lp)
        )
    # real agent traffic: a recorded request cold (nonce) and its follow-up on a warm prefix
    for b in bodies:
        out += [
            Workload("agentic_cold", 0, 8, tag=b),
            Workload("agentic_warm", 0, 30, tag=b),
        ]
    return out


# -- statistics -------------------------------------------------------------------------------------------------------------
def deltas_pct(base: list[float], cand: list[float]) -> list[float]:
    return [(c / b - 1.0) * 100.0 for b, c in zip(base, cand, strict=True) if b > 0]


# a percentile bootstrap of the median under-covers at a handful of samples (n=4 spans about 87 %): below this the order-statistic interval is used
EXACT_BELOW = 8


def exact_median_ci(xs: list[float], conf: float = CONF) -> tuple[float, float]:
    """Distribution-free interval of the median from order statistics: [x_(k), x_(n+1-k)] with the largest k whose coverage is at least
    ``conf``. Unbounded when even [min, max] covers less (n < 6 at 95 %): too few samples cannot decide anything."""
    n = len(xs)
    alpha = (1 - conf) / 2
    k, tail = 0, 0.0
    for j in range(n):
        tail += math.comb(n, j) / 2**n
        if tail > alpha:
            break
        k = j + 1
    if k < 1:
        return (-math.inf, math.inf)
    ordered = sorted(xs)
    return (ordered[k - 1], ordered[n - k])


def half_ci(xs: list[float], conf: float = CONF) -> tuple[float, float]:
    """One residency's interval: bootstrap from 8 samples, a t interval from 3 (the order-statistic interval is unbounded below 6)."""
    return bootstrap_ci(xs, conf) if len(xs) >= EXACT_BELOW else t_interval(xs, conf)


def halved_estimate(
    first: list[float], second: list[float], conf: float = CONF
) -> dict:
    """The effect of a candidate when both servers were reloaded in REVERSED order half-way: the process bias of whichever arm loaded first
    adds to the delta in one half and subtracts in the other, so the mean of the halves' medians is the effect and half their difference is
    the bias (A/A 27B: a steady +1 % decode delta of the second-loaded arm). The interval is the mean of the halves' bootstrap bounds."""
    m1, m2 = statistics.median(first), statistics.median(second)
    (l1, h1), (l2, h2) = half_ci(first, conf), half_ci(second, conf)
    return {
        "effect": (m1 + m2) / 2.0,
        "bias": (m1 - m2) / 2.0,
        "ci": ((l1 + l2) / 2.0, (h1 + h2) / 2.0),
    }


def t_crit(conf: float, df: int) -> float:
    """Two-sided Student t quantile: the table for df <= 9, else the Cornish-Fisher expansion about the normal quantile (error < 0.2 % at df 10)."""
    if df < 1:
        raise ValueError("t_crit needs df >= 1")
    table = T_CRIT.get(conf)
    if table is not None and df <= len(table):
        return table[df - 1]
    if df < 10:
        raise ValueError(f"no t table for conf={conf} at df={df}")
    z = statistics.NormalDist().inv_cdf(1.0 - (1.0 - conf) / 2.0)
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def cluster_estimate(parts: list[list[float]], conf: float = CONF) -> dict:
    """The effect over K server residencies whose load order alternates (even index: base first). Each residency's median delta is one
    cluster, so the interval counts PROCESSES (mean of the K medians +- t(K-1) * sd / sqrt(K)): between-process variance is estimated, not
    assumed away, and the load-order bias cancels in the mean. ``bias`` is half the gap between the two orders, ``between_sd`` the sd of the
    residency medians (what a single residency's own interval cannot see). ``parts`` has an even count of at least 4."""
    meds = [statistics.median(x) for x in parts]
    k = len(meds)
    mean = sum(meds) / k
    sd = statistics.stdev(meds)
    half = t_crit(conf, k - 1) * sd / math.sqrt(k)
    even, odd = meds[0::2], meds[1::2]
    return {
        "effect": mean,
        "bias": (sum(even) / len(even) - sum(odd) / len(odd)) / 2.0,
        "ci": (mean - half, mean + half),
        "between_sd": sd,
    }


def t_interval(xs: list[float], conf: float = CONF) -> tuple[float, float]:
    """Student t interval of the mean of ``len(xs)`` >= 3 cluster values (arm swaps): the order-statistic interval is unbounded below 6."""
    k = len(xs)
    mean = sum(xs) / k
    half = t_crit(conf, k - 1) * statistics.stdev(xs) / math.sqrt(k)
    return (mean - half, mean + half)


def bootstrap_ci(
    xs: list[float], conf: float = CONF, boot: int = BOOT, seed: int = 1
) -> tuple[float, float]:
    """Percentile bootstrap interval of the median (deterministic for a given input)."""
    n = len(xs)
    if n < EXACT_BELOW:
        return exact_median_ci(xs, conf)
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(xs, k=n)) for _ in range(boot))
    lo = meds[int((1 - conf) / 2 * boot)]
    hi = meds[min(boot - 1, int((1 + conf) / 2 * boot))]
    return (lo, hi)


def spearman(xs: list[float]) -> float:
    """Rank correlation of the samples with their index: +1 a strictly rising series, -1 a strictly falling one."""
    n = len(xs)
    if n < 3:
        return 0.0
    order = sorted(range(n), key=lambda i: xs[i])
    rank = [0.0] * n
    i = 0
    while i < n:  # ties share their mean rank
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2.0
        i = j + 1
    mx = (n - 1) / 2.0
    num = sum((k - mx) * (rank[k] - mx) for k in range(n))
    den = sum((k - mx) ** 2 for k in range(n))
    return num / den if den else 0.0


def _moves_with_base(
    base: list[float],
    cand: list[float],
    halves: list[list[int]] | None,
    finding: dict,
) -> bool:
    """True when the candidate's drift is shared by the base arm: the paired ratio cand/base (later half over earlier half, per residency)
    moved by less than half of the candidate's own growth. A step the whole machine took (clocks, a neighbour job) crosses the
    per-arm growth threshold in one arm and just misses it in the other; the ratio does not move, so it is not the candidate's state."""
    growth = ratio_growth_pct(base, cand, halves)
    return growth is not None and abs(growth) < 0.5 * abs(finding["growth_pct"])


def ratio_growth_pct(
    base: list[float], cand: list[float], halves: list[list[int]] | None
) -> float | None:
    """How far the paired ratio cand/base moved from the earlier to the later half of the repeats (median over the residencies), in
    percent; None when no residency has enough pairs to judge. Zero while both arms rise or fall together: the paired delta is a ratio
    of adjacent samples, so a common trend (clocks, thermals, a neighbour) cancels in it and only a trend of ONE arm moves it."""
    idx = halves or [list(range(len(base)))]
    growths = []
    for ix in idx:
        r = [cand[i] / base[i] for i in ix if base[i] > 0]
        if len(r) < DRIFT_MIN_N:
            continue
        half = len(r) // 2
        lo, hi = statistics.median(r[:half]), statistics.median(r[-half:])
        if lo > 0:
            growths.append((hi / lo - 1.0) * 100.0)
    return statistics.median(growths) if growths else None


def drift_of(xs: list[float], group: int = 1) -> dict | None:
    """A within-arm trend: samples of one repeated request that rise (or fall) with the repeat index are state accumulating in the
    engine, not noise. The series is judged whole, or per residency (``group`` samples between restarts); the finding names the growth
    of the later half over the earlier half. None when nothing trends."""
    segs = (
        [xs]
        if group <= 1
        else [xs[i : i + group] for i in range(0, len(xs) - group + 1, group)]
    )
    judged = [seg for seg in segs if len(seg) >= DRIFT_MIN_N]
    hits = []
    for seg in judged:
        half = len(seg) // 2
        lo, hi = statistics.median(seg[:half]), statistics.median(seg[-half:])
        if lo <= 0 or abs(hi - lo) < ABS_FLOOR_MS:
            continue
        growth = (hi / lo - 1.0) * 100.0
        rho = spearman(seg)
        if abs(rho) >= DRIFT_RHO and abs(growth) >= DRIFT_GROWTH_PCT:
            hits.append((rho, growth))
    if not hits or len(hits) < math.ceil(len(judged) / 4):
        return None
    return {
        "rho": round(statistics.median(h[0] for h in hits), 2),
        "growth_pct": round(statistics.median(h[1] for h in hits), 1),
        "segments": f"{len(hits)}/{len(judged)}",
    }


def grouped(d: list[float], group: int) -> list[float]:
    """Deltas of blocks that shared one pair of server processes (``group`` consecutive blocks) are not independent: one value per group
    (their median), so the interval counts processes, not requests."""
    if group <= 1:
        return d
    return [
        statistics.median(d[i : i + group]) for i in range(0, len(d) - group + 1, group)
    ]


def split_residencies(
    base: list[float], cand: list[float], residency: list[int] | None
) -> list[list[int]] | None:
    """The sample indices of each server residency (consecutive restarts alternate the load order), or None when the series is one
    residency or too short per residency to stand alone. Four or more residencies with ``RES_MIN`` pairs each are clusters; otherwise
    two halves of ``HALF_MIN`` pairs; an odd count keeps the first even number (the load orders must balance)."""
    if not residency or len(residency) != len(base) or len(base) != len(cand):
        return None
    groups: dict[int, list[int]] = {}
    for i, r in enumerate(residency):
        groups.setdefault(r, []).append(i)
    ordered = [groups[r] for r in sorted(groups)]
    # order-aware: labels (2j, 2j+1) are one base-first / cand-first pair, kept together or dropped together
    full = [
        g
        for j in sorted({r // 2 for r in groups})
        if len(groups.get(2 * j, ())) >= RES_MIN
        and len(groups.get(2 * j + 1, ())) >= RES_MIN
        for g in (groups[2 * j], groups[2 * j + 1])
    ]
    if len(full) >= 4:
        return full
    if len(ordered) >= 2 and min(len(ordered[0]), len(ordered[1])) >= HALF_MIN:
        return ordered[:2]
    return None


def estimate_of(parts: list[list[float]], conf: float = CONF) -> dict:
    return (
        cluster_estimate(parts, conf)
        if len(parts) >= 4
        else halved_estimate(parts[0], parts[1], conf)
    )


def summarize(
    w: Workload,
    base: list[float],
    cand: list[float],
    tol_pct: float = TOL_PCT,
    group: int = 1,
    residency: list[int] | None = None,
) -> dict:
    """The row of one workload: medians, the median paired delta with its interval, and the verdict
    (regression / ok / improvement / inconclusive). ``worse`` is the delta signed so that positive = the candidate is worse."""
    d = grouped(deltas_pct(base, cand), group)
    n = len(d)
    if n == 0:
        return {
            "metric": w.name,
            "n_pairs": 0,
            "verdict": "inconclusive",
            "why": "no pairs",
        }
    halves = split_residencies(base, cand, residency) if group <= 1 else None
    # the process bias of the arm that loaded first flips sign between the halves and cancels
    if halves:
        parts = [
            deltas_pct([base[i] for i in ix], [cand[i] for i in ix]) for ix in halves
        ]
        est = estimate_of(parts)
        med, (lo, hi) = est["effect"], est["ci"]
    else:
        est = None
        med = statistics.median(d)
        lo, hi = bootstrap_ci(d)
        if (
            3 <= n < 6
            # a few arm swaps (each one process pair) or a few long pairs (a 32K cold prefill, capped at 5 pairs): a t interval over them, not the unbounded order statistics (fv2-aa-gm-1201: ttft_cold@32k stopped at its 5-pair cap with CI [None, None])
        ):
            med = sum(d) / n
            lo, hi = t_interval(d)
    sign = -1.0 if w.higher_is_better else 1.0
    worse_lo, worse_hi = (sign * hi, sign * lo) if sign < 0 else (lo, hi)
    worse_med = sign * med
    small = (
        w.metric == "ttft_ms"
        and abs(statistics.median(cand) - statistics.median(base)) < ABS_FLOOR_MS
    )
    # the granularity floor genuinely applies only when the whole interval, in ms, is below the timer floor; a 23 % interval on 10 ms is not that
    half_ms = (
        (hi - lo) / 2.0 / 100.0 * statistics.median(base)
        if math.isfinite(hi - lo)
        else math.inf
    )
    floor_applies = small and half_ms < ABS_FLOOR_MS
    if n < min_n(w, group):
        verdict = "inconclusive"
    elif (
        worse_lo > tol_pct
        and not small
        and (n >= SMALL_N or worse_lo > SMALL_N_EFFECT_PCT)
    ):
        verdict = "regression"
    elif (
        worse_hi < -tol_pct
        and not small
        and (n >= SMALL_N or -worse_hi > SMALL_N_EFFECT_PCT)
    ):
        verdict = "improvement"
    elif (
        worse_hi <= tol_pct
        or (small and floor_applies)
        or (w.kind == "ttft_warm" and half_ms < WARM_FLOOR_MS)
        # a warm cell whose whole interval is under the ms floor cannot tell its effect from level noise: ok (a decided regression / improvement above still wins)
    ):
        verdict = "ok"
    else:
        verdict = "inconclusive"
    if (
        est
        and len(halves or ()) == 2
        and abs(est["bias"]) > tol_pct
        and verdict != "inconclusive"
        # a few ms of process bias on a warm TTFT of tens of ms is under the warm floor
        and not (
            w.kind == "ttft_warm"
            and abs(est["bias"]) / 100.0 * statistics.median(base) < WARM_FLOOR_MS
        )
    ):
        # the two server processes differ by more than the tolerance: two residencies cannot tell process variance from an effect
        verdict = "inconclusive"
    # M28: significantly worse but under the magnitude floor (the tolerance) is real, reported, and not a regression
    real_under_floor = verdict == "ok" and worse_lo > 0 and not small
    segs = (  # a reload restarts the engine: each residency is judged on its own
        [
            [(a, [x[i] for i in ix]) for a, x in (("base", base), ("cand", cand))]
            for ix in halves
        ]
        if halves
        else [[("base", base), ("cand", cand)]]
    )
    drift = {}
    for seg in segs:
        for a, x in seg:
            f = drift_of(x, group)
            if f and a not in drift:
                drift[a] = f
    if len(drift) == 1:
        (only,) = drift
        other = "base" if only == "cand" else "cand"
        if _moves_with_base(base, cand, halves, drift[only]):
            drift[other] = {
                **drift[only],
                "common_mode": True,
                # both arms moved together (one just missed the detection line): the machine or the engine, not the candidate
            }
    common_mode = None
    if set(drift) == {"base", "cand"}:
        g = ratio_growth_pct(base, cand, halves)
        flat = min(tol_pct, 0.5 * min(abs(f["growth_pct"]) for f in drift.values()))
        # a warm TTFT is a few ms: both arms drifting and the pairs' ratio moving by less than the warm floor in ms is level noise, not an effect
        warm_noise = (
            w.kind == "ttft_warm"
            and g is not None
            and abs(g) / 100.0 * statistics.median(base) < WARM_FLOOR_MS
        )
        if g is not None and (abs(g) < flat or warm_noise):
            # both arms rose together: the pairs still compare them
            common_mode = {"arms": drift, "ratio_growth_pct": round(g, 2)}
            drift = {}
    # fails closed: a number that moves with the repeat index in ONE arm (or against the other) is not a measurement
    if drift:
        verdict = "drift"
    return {
        "metric": w.name,
        "drift": drift or None,
        **({"common_mode_drift": common_mode} if common_mode else {}),
        "unit": "tok/s" if w.higher_is_better else "ms",
        "n_pairs": n,
        "base_median": round(statistics.median(base), 3),
        "cand_median": round(statistics.median(cand), 3),
        "delta_pct": round(med, 2),
        "ci_pct": [
            round(lo, 2) if math.isfinite(lo) else None,
            round(hi, 2) if math.isfinite(hi) else None,
        ],
        "worse_ci_pct": [
            round(worse_lo, 2) if math.isfinite(worse_lo) else None,
            round(worse_hi, 2) if math.isfinite(worse_hi) else None,
        ],
        "mde_pct": round((hi - lo) / 2.0, 2) if math.isfinite(hi - lo) else None,
        "tol_pct": tol_pct,
        "worse_pct": round(worse_med, 2),
        "real_under_floor": real_under_floor,
        "verdict": verdict,
        **(
            {
                "bias_pct": round(est["bias"], 2),
                "residency_pairs": [len(g) for g in halves],
                **(
                    {"between_sd_pct": round(est["between_sd"], 2)}
                    if "between_sd" in est
                    else {}
                ),
            }
            if est and halves
            else {}
        ),
    }


# -- sampling ---------------------------------------------------------------------------------------------------------------
def header_float(resp, key: str) -> float | None:
    v = resp.headers.get(HEADERS[key])
    try:
        return None if v in (None, "") else float(v)
    except ValueError:
        return None


def ask(
    client,
    model: str,
    text: str,
    max_tokens: int,
    timeout: float = 600.0,
    min_tokens: int | None = None,
) -> dict:
    """One non-streaming request: the engine's own numbers (response headers) and the client wall time. ``min_tokens`` (the engine's vLLM-named option: EOS masked until
    N tokens) is NOT what a decode-rate sample sends: it runs the row un-pipelined (0 pipelined steps), so the rate would be the slow path's. A sample gets its length from its prompt."""
    t0 = time.perf_counter()
    timeout = capped_timeout(
        max(timeout, request_timeout_s(len(text) // 3))
    )  # a prompt's tokens are at least a third of its characters
    try:
        with beating(f"{model} {len(text)} chars"):
            r = client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": text}],
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "enable_thinking": False,
                    **({"min_tokens": min_tokens} if min_tokens else {}),
                },
                timeout=timeout,
            )
    except Exception as exc:
        if (
            deadline_hit()
        ):  # the capped timeout fired: end the job cleanly with its partial pairs
            raise DeadlineExceeded(
                f"request still running at the job deadline ({type(exc).__name__})"
            ) from exc
        raise
    wall = (time.perf_counter() - t0) * 1000.0
    if r.status_code != 200:
        raise RuntimeError(
            f"POST /v1/chat/completions -> {r.status_code}: {r.text[:200]}"
        )
    payload = r.json()
    usage = payload.get("usage") or {}
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    copy_result = measure(
        text,
        (message.get("reasoning_content") or "") + (message.get("content") or ""),
        prompt_ids=payload.get("prompt_ids"),
        reply_ids=payload.get("reply_ids"),
        model=model,
    )
    return {
        **copy_result,
        "ttft_ms": header_float(r, "ttft_ms"),
        "decode_tps": header_float(r, "decode_tps"),
        "cached": int(header_float(r, "cached") or 0),
        "wall_ms": wall,
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
    }


class Sampler:
    """The requests of one arm's workloads: prompts that make each sample mean what its name says."""

    def __init__(
        self,
        client,
        model: str,
        workloads: list[Workload],
        decode_tokens: int = 128,
        bodies: dict[str, dict] | None = None,
        nonce: str | None = None,
        log_path: Path | None = None,
        pipelinable: bool = False,
        arm: str = "",
    ):
        self.client, self.model, self.decode_tokens = client, model, decode_tokens
        self.log_path, self.pipelinable = log_path, pipelinable
        self.pipe_stats = {
            "samples": 0,
            "pipelined_steps": 0,
            "decode_steps": 0,
            "zero_pipelined": 0,
        }
        PIPE_STATS.append((arm, self.pipe_stats))
        self.bodies = bodies or {}
        self.warm: dict[int, str] = {}
        self.conc: dict[tuple[int, int], str] = {}
        # the warm / prefix prompts carry this nonce: BOTH ARMS MUST GET THE SAME ONE (see ``residency_nonce``)
        self.nonce = nonce or uuid.uuid4().hex[:8]
        self.n = 0
        ask(client, model, "Say hello in one short sentence.", 8)  # warm-up, discarded
        ask(client, model, COUNT_PROMPT, 16)
        # each TTFT target's notes, fitted with this server's own tokenizer: the same model on both arms gives the same notes
        self.notes = fit_targets(
            workloads,
            lambda text: count_tokens(client, model, text),
            PREFIX_TAIL_MARGIN,
        )
        for w in workloads:
            if w.kind in ("ttft_warm", "ttft_prefix") and w.size not in self.warm:
                self.warm[w.size] = self._text(w.size, "p")
                ask(
                    client, model, self.warm[w.size], 1
                )  # fills the prefix cache, not measured
        for w in workloads:
            if w.kind in (CONC_KIND, DECODE_CTX_KIND):
                for i in range(int(w.tag or 1)):
                    if (w.size, i) not in self.conc:
                        # no per-arm nonce: both arms decode the same text, so the draft acceptance is the same
                        self.conc[(w.size, i)] = (
                            f"[conc {i}] " + facts(self.n_facts(w.size)) + CONC_ASK
                        )
                        ask(client, model, self.conc[(w.size, i)], 1)
        for w in workloads:
            if w.kind == "agentic_warm" and w.tag in self.bodies:
                self.post(
                    self.body(w.tag, ""), 1
                )  # the recorded request itself fills the prefix cache
        # one discarded sample of every workload: the first request of a shape after a load is slow (kernels, page-in)
        for w in workloads:
            with contextlib.suppress(RuntimeError):
                self.sample(w, "warmup")

    def enter(self) -> None:
        """A resident arm is always ready."""

    def body(self, tag: str, nonce: str, follow_up: bool = False) -> dict:
        """The recorded request ``tag``: with a nonce prefixed to its first message (a cold prompt), or with a follow-up turn appended."""
        b = json.loads(json.dumps(self.bodies[tag]))
        msgs = b["messages"]
        if nonce and not follow_up:
            first = msgs[0]
            if isinstance(first.get("content"), str):
                first["content"] = f"[cold {nonce}] " + first["content"]
            elif (
                isinstance(first.get("content"), list)
                and first["content"]
                and isinstance(first["content"][0], dict)
            ):
                first["content"].insert(0, {"type": "text", "text": f"[cold {nonce}]"})
        if follow_up:
            msgs += [
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": f"Continue. {nonce}"},
            ]
        for k in ("stream", "stream_options"):
            b.pop(k, None)
        return cast("dict[str, Any]", b)

    def post(self, body: dict, max_tokens: int) -> dict:
        t0 = time.perf_counter()
        size = len(json.dumps(body)) // 3
        with beating(f"{self.model} body {size} tok"):
            r = self.client.post(
                "/v1/chat/completions",
                json={
                    **body,
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "stream": False,
                },
                timeout=capped_timeout(max(900.0, request_timeout_s(size))),
            )
        wall = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            raise RuntimeError(
                f"POST /v1/chat/completions -> {r.status_code}: {r.text[:200]}"
            )
        return {
            "ttft_ms": header_float(r, "ttft_ms"),
            "decode_tps": header_float(r, "decode_tps"),
            "cached": int(header_float(r, "cached") or 0),
            "wall_ms": wall,
        }

    def _text(self, target: int, tag: str) -> str:
        return f"[{tag} {self.nonce}] " + notes_text(self.n_facts(target))

    def n_facts(self, target: int) -> int:
        """The fitted notes of a TTFT target. A target that was not fitted is a sample that cannot be what its name says."""
        if target not in self.notes:
            raise RuntimeError(f"no fitted prompt for {target} tokens")
        return self.notes[target][0]

    def _timed(self, fn, text: str, max_tokens: int, single: bool) -> dict:
        """``fn(client, model, text, max_tokens)`` plus the engine's pipelined-step count of that request, read from the server log's "round driver idle" line (the row
        pipelines plain decode steps; a request option such as min_tokens turns it off). On a pipelinable model a single-stream sample with none is NotPipelined."""
        path = getattr(self, "log_path", None)
        mark = Path(path).stat().st_size if path and Path(path).exists() else None
        r: dict[str, Any] = fn(self.client, self.model, text, max_tokens)
        if mark is None or getattr(self, "pipe_blind", False):
            return r
        burst = None
        t_end = time.monotonic() + PIPE_LOG_WAIT_S
        while True:
            with Path(cast(str, path)).open("rb") as f:
                f.seek(mark)
                text_new = f.read().decode("utf-8", "replace")
            new = idle_steps(text_new)
            # the request's own burst is the longest one since it started
            burst = max(new, default=None)
            if burst is not None or time.monotonic() >= t_end:
                break
            time.sleep(0.2)
        if burst is None:
            # this server's log carries no "round driver idle" line (another log level / path): do not wait for it on every sample
            self.pipe_blind = True
            return r
        steps, ahead = burst
        r["decode_steps"], r["pipelined_steps"] = steps, ahead
        st = getattr(self, "pipe_stats", None)
        if st is not None:
            st["samples"] += 1
            st["decode_steps"] += steps
            st["pipelined_steps"] += ahead
            st["zero_pipelined"] += int(ahead == 0)
        # the engine's own engagement decides, not the catalog: the request ran as a PLAIN row ("Round driver engaged without drafting") and still pipelined nothing. A drafting row (Flash-Next
        # MTP, the 27B DFlash2) runs rounds, not plain pipelined steps: fv2-aa-fn-1201 called every decode sample of Flash-Next INFRA on the catalog guess.
        if (
            PLAIN_ROW.search(text_new)
            and single
            and steps >= PIPE_MIN_STEPS
            and ahead == 0
        ):
            raise NotPipelined(
                f"a decode sample ran {steps} steps with 0 pipelined on a model that pipelines plain rows: the engaged path is not the one users get"
            )
        return r

    def _conc_sample(self, w: Workload) -> dict:
        """``int(w.tag)`` simultaneous streams from warm prompts: the engine's own per-stream decode tokens/s, averaged. A sample whose streams did
        not run together, or whose prompt was not served from the cache, is not what its name says."""
        texts = [self.conc[(w.size, i)] for i in range(int(w.tag or 1))]
        # an unmeasured repeat: the prompt is the newest in the cache (the same reason as ttft_warm) and a hit is checked
        for t in texts:
            if not ask(self.client, self.model, t, 1)["cached"]:
                raise CacheMissError(
                    f"{w.name}: a warm prompt reported cached_tokens=0"
                )
        spans: list[tuple[float, float]] = []

        def one(t: str) -> dict:
            t0 = time.perf_counter()
            r = self._timed(ask, t, self.decode_tokens, single=len(texts) == 1)
            spans.append(
                (t0 + (r["ttft_ms"] or 0.0) / 1000.0, time.perf_counter())
            )  # the decode window: from the first token to the end
            return r

        with cf.ThreadPoolExecutor(max_workers=len(texts)) as pool:
            rs = list(pool.map(one, texts))
        for r in rs:
            if r["completion_tokens"] < self.decode_tokens * 0.8:
                raise TooFewTokens(
                    f"{w.name}: too few tokens: the model stopped a stream after {r['completion_tokens']} tokens"
                )
            if r["decode_tps"] is None:
                raise RuntimeError(f"{w.name}: the response carried no decode header")
        if len(spans) > 1 and overlap_fraction(spans) < CONC_MIN_OVERLAP:
            raise RuntimeError(
                f"{w.name}: the streams ran {overlap_fraction(spans):.0%} together (under {CONC_MIN_OVERLAP:.0%}): not a concurrent sample"
            )
        return {
            "ttft_ms": max(r["ttft_ms"] or 0.0 for r in rs),
            "decode_tps": statistics.fmean(r["decode_tps"] for r in rs),
            "cached": min(r["cached"] for r in rs),
            "wall_ms": max(r["wall_ms"] for r in rs),
            "completion_tokens": sum(r["completion_tokens"] for r in rs),
            "prompt_tokens": rs[0]["prompt_tokens"],
        }

    def sample(self, w: Workload, shared_nonce: str) -> dict:
        """``shared_nonce`` is the same for both arms of a pair (the same prompt text); each arm's cache is its own."""
        if w.is_agentic:
            if w.tag not in self.bodies:
                raise RuntimeError(
                    f"{w.name}: no recorded request body {w.tag!r} (set {AGENT_BODIES_ENV} to a directory of agent request bodies)"
                )
            if w.kind == "agentic_cold":
                r = self.post(self.body(w.tag, shared_nonce), 1)
                if r["cached"]:
                    raise RuntimeError(
                        f"{w.name}: a nonce-prefixed recorded request reported cached_tokens={r['cached']}"
                    )
            else:
                r = self.post(self.body(w.tag, shared_nonce, follow_up=True), 1)
                if not r["cached"]:
                    raise RuntimeError(
                        f"{w.name}: a follow-up on a recorded request reported cached_tokens=0"
                    )
            return r
        if w.kind == "decode":
            new_prompt = w.tag in ("code_new", "prose_new", "zh_new")
            length = max(384, self.decode_tokens) if new_prompt else self.decode_tokens
            r = self._timed(
                ask,
                f"[{shared_nonce}] {PROMPTS.get(w.tag, COUNT_PROMPT)}",
                length,
                single=True,
            )
            if r["completion_tokens"] < (300 if new_prompt else length * 0.8):
                raise TooFewTokens(
                    f"decode sample: too few tokens: the model stopped after {r['completion_tokens']} tokens"
                )
            return r
        if w.kind in (CONC_KIND, DECODE_CTX_KIND):
            return self._conc_sample(w)
        if w.kind == "ttft_cold":
            r = ask(
                self.client,
                self.model,
                f"[cold {shared_nonce}] " + notes_text(self.n_facts(w.size)),
                1,
            )
            if r["cached"]:
                raise RuntimeError(
                    f"{w.name}: a nonce-prefixed prompt reported cached_tokens={r['cached']}"
                )
            return r
        if w.kind == "ttft_warm":
            # the engine keeps a few exact-repeat replays (3, LRU): the other workloads' prompts evict this one, so the same sample ran 110 ms
            # while several workloads were live and 30 ms once they stopped (a false drift). An unmeasured repeat just before makes it the newest.
            ask(self.client, self.model, self.warm[w.size], 1)
            r = ask(self.client, self.model, self.warm[w.size], 1)
            if not r["cached"]:
                raise CacheMissError(
                    f"{w.name}: a repeated prompt reported cached_tokens=0 (no prefix cache hit)"
                )
            # FAIL CLOSED on a partial replay: when the exact entry is missing the engine serves the last grid checkpoint (a 32768-token prompt: 30720 cached, TTFT 1.35 s against 0.09 s, C24) and
            # that is a cache finding, not noise to ask away. A partial hit on both arms is N/A with the reason, on the candidate alone a lost cache (FAIL when the base fully hits): _decide_cache_miss.
            if r["prompt_tokens"] - r["cached"] > WARM_TAIL_MAX:
                raise CacheMissError(
                    f"{w.name}: a repeated prompt was served a partial prefix (cached_tokens {r['cached']} of {r['prompt_tokens']}: a {r['prompt_tokens'] - r['cached']}-token tail was prefilled again)"
                )
            return r
        if w.kind == "ttft_prefix":
            r = ask(
                self.client,
                self.model,
                self.warm[w.size]
                + prefix_tail(
                    shared_nonce, self.__dict__.setdefault("tails_used", set())
                ),
                1,
            )
            if not r["cached"]:
                raise CacheMissError(
                    f"{w.name}: a cached prefix plus a fresh tail reported cached_tokens=0"
                )
            if r["prompt_tokens"] - r["cached"] > PIECE_TOKENS:
                raise NotApplicableError(
                    f"{w.name}: the fresh tail was {r['prompt_tokens'] - r['cached']} tokens, over one {PIECE_TOKENS}-token piece (a second weight pass would be timed): "
                    "this family's prefix cache restores only at coarse checkpoints, so the cell is not applicable"
                )
            return r
        raise ValueError(w.kind)


@dataclass
class Run:
    pairs: dict[str, dict[str, list[float]]] = field(
        default_factory=dict
    )  # workload -> {"base": [...], "cand": [...]} of the metric
    wall: dict[str, dict[str, list[float]]] = field(
        default_factory=dict
    )  # the client wall time next to it
    stopped: dict[str, str] = field(default_factory=dict)
    na: set[str] = field(
        default_factory=set
        # workloads that cannot be measured on this model by design (NotApplicableError): a subset of ``failed``
    )
    infra: set[str] = field(
        default_factory=set
        # NotPipelined: the engaged path was not the one users get (a subset of ``failed``)
    )
    cache_lost: set[str] = field(
        default_factory=set
        # warm-cache precondition missed in the candidate only: a regression (a subset of ``failed``)
    )
    failed: dict[str, str] = field(
        default_factory=dict
        # a workload whose sample was not what its name says (cached 0, a short generation, no header)
    )
    prompt_tokens: dict[str, list[int]] = field(
        default_factory=dict
    )  # the server's own prompt count of each sampled request (the measured size)
    copied: dict[str, list[dict]] = field(default_factory=dict)
    res: dict[str, list[int]] = field(
        default_factory=dict
    )  # the residency index (0 before the half-way reload, 1 after) of each pair


def ready(w: Workload, row: dict, tol_pct: float = TOL_PCT) -> bool:
    """Sampling can stop: the interval is already narrower than half the tolerance, so more samples would only confirm that the effect
    sits on the tolerance itself (a decided cell stops through the 99 % early rule). A cell that drifts is void and stops at once. A fixed width target above the tolerance
    (ttft 3 % against 2 %) stopped cells that could not yet decide and reported them as 'narrow enough' (A/A: 27B warm TTFT, 2.83 %).
    The verdict is read once, from the final interval: stopping on the first interval that happens to clear the tolerance would inflate the 95 %."""
    mde = row.get("mde_pct")
    if row.get("verdict") == "drift":
        return True
    if (
        mde is not None
        and w.kind == "ttft_warm"
        and row.get("base_median")
        and mde / 100.0 * row["base_median"] < WARM_FLOOR_MS
        and row.get("n_pairs", 0) >= min_n(w)
    ):
        # the interval is already narrower than the warm floor in ms: more pairs only measure the machine's level noise
        return True
    return mde is not None and mde <= tol_pct / 2.0


# peeking at every block spends alpha: an early stop on a decisive three-valued verdict needs this wider interval
EARLY_CONF = 0.99


def decisive_early(
    w: Workload,
    base: list[float],
    cand: list[float],
    tol_pct: float,
    group: int = 1,
    residency: list[int] | None = None,
) -> str | None:
    """M29 (Pinpoint-style): the verdict a cell already has at EARLY_CONF, or None while it is undecided. Only undecided cells keep
    sampling; the final verdict is still read from the 95 % interval."""
    d = grouped(deltas_pct(base, cand), group)
    if len(d) < min_n(w, group):
        return None
    halves = split_residencies(base, cand, residency) if group <= 1 else None
    if halves:
        parts = [
            deltas_pct([base[i] for i in ix], [cand[i] for i in ix]) for ix in halves
        ]
        lo, hi = estimate_of(parts, EARLY_CONF)["ci"]
    else:
        lo, hi = bootstrap_ci(d, conf=EARLY_CONF)
    sign = -1.0 if w.higher_is_better else 1.0
    worse_lo, worse_hi = (sign * hi, sign * lo) if sign < 0 else (lo, hi)
    if worse_lo > tol_pct:
        return "regression"
    if worse_hi < tol_pct:
        return "ok"
    return None


def decide(
    run: Run,
    live: list[Workload],
    block: int,
    tol_pct: float,
    group: int = 1,
    halved: int = 0,
) -> list[Workload]:
    """The workloads still sampling after ``block`` blocks: those whose interval is not narrow enough and whose cap is not reached."""
    nxt = []
    for w in live:
        if block < min_n(w, group) * group:
            nxt.append(w)
            continue
        p = run.pairs[w.name]
        row = summarize(w, p["base"], p["cand"], tol_pct, group, run.res.get(w.name))
        early = decisive_early(
            w, p["base"], p["cand"], tol_pct, group, run.res.get(w.name)
        )
        if (
            halved and len(row.get("residency_pairs", ())) < halved
        ):  # a reload is planned: no stop on a single residency's biased number
            early = None
            row = {**row, "mde_pct": None} if row["verdict"] != "drift" else row
        if row["verdict"] == "drift":
            run.stopped[w.name] = (
                f"drift after {row['n_pairs']} {'pairs' if group == 1 else 'arm swaps'}: the number moves with the repeat index, more samples cannot fix it"
            )
        elif ready(w, row, tol_pct):
            run.stopped[w.name] = (
                f"interval narrow enough after {row['n_pairs']} {'pairs' if group == 1 else 'arm swaps'}"
            )
        elif early is not None:
            run.stopped[w.name] = (
                f"decisive ({early}) at {EARLY_CONF:.0%} after {row['n_pairs']} {'pairs' if group == 1 else 'arm swaps'}"
            )
        elif row["n_pairs"] * group >= w.max_pairs:
            run.stopped[w.name] = f"pair cap {w.max_pairs}"
        else:
            nxt.append(w)
    return nxt


def record(
    run: Run,
    w: Workload,
    got: dict,
    block: int,
    order: str,
    emit: Callable[[dict], None],
    residency: int = 0,
) -> None:
    vals = {a: got[a][w.metric] for a in got}
    if any(v is None for v in vals.values()):
        raise RuntimeError(
            f"{w.name}: the response carried no X-Yunshu-{'Decode-Tps' if w.metric == 'decode_tps' else 'TTFT-Ms'} header (engine-side numbers are required)"
        )
    for arm in got:
        run.pairs[w.name][arm].append(float(vals[arm]))
        run.wall[w.name][arm].append(got[arm]["wall_ms"])
    run.res.setdefault(w.name, []).append(residency)
    for arm in got:
        if w.higher_is_better:
            run.copied.setdefault(w.name, []).append(
                {k: got[arm].get(k) for k in ("copied", "copied_source")}
            )
        if got[arm].get("prompt_tokens"):
            run.prompt_tokens.setdefault(w.name, []).append(
                int(got[arm]["prompt_tokens"])
            )
    emit(
        {
            "t": "pair",
            "workload": w.name,
            "block": block,
            "base": vals["base"],
            "cand": vals["cand"],
            "order": order,
            "residency": residency,
            # recorded on every warm sample
            **(
                {
                    "cached_base": got["base"]["cached"],
                    "cached_cand": got["cand"]["cached"],
                }
                if w.kind == "ttft_warm"
                else {}
            ),
            "wall_base_ms": round(got["base"]["wall_ms"], 3),
            "wall_cand_ms": round(got["cand"]["wall_ms"], 3),
        }
    )


def run_chunk(
    arms, live: list[Workload], run: Run, block: int, chunk: int, emit
) -> None:
    """``chunk`` paired blocks with one arm resident at a time: the first arm answers the chunk's samples, the second the same ones."""
    first, second = (("base", "cand"), ("cand", "base"))[(block // chunk) % 2]
    nonces = {(b, w.name): uuid.uuid4().hex[:10] for b in range(chunk) for w in live}
    got: dict[tuple[int, str], dict] = {}
    # a warm cell whose cache a restarted arm did not hold: both arms is the machine (N/A), the candidate alone a lost cache
    missed: dict[str, dict[str, Exception]] = {}
    for arm in (first, second):
        arms[arm].enter()
        for b in range(chunk):
            for w in list(live):
                if w.name in run.failed or arm in missed.get(w.name, {}):
                    continue
                try:
                    got.setdefault((b, w.name), {})[arm] = arms[arm].sample(
                        w, nonces[(b, w.name)]
                    )
                except CacheMissError as exc:
                    missed.setdefault(w.name, {})[arm] = exc
                except RuntimeError as exc:
                    run.failed[w.name] = str(exc)[:300]
                    if isinstance(exc, NotApplicableError):
                        run.na.add(w.name)
                    elif isinstance(exc, InfraSample):
                        run.infra.add(w.name)
    for name, by_arm in missed.items():
        miss_exc = next(iter(by_arm.values()))
        if len(by_arm) == 2:
            run.na.add(name)
            run.failed[name] = f"both arms: {miss_exc}"[:300]
        elif "cand" in by_arm:
            run.cache_lost.add(name)
            run.failed[name] = (
                f"the candidate lost the warm cache, the base kept it: {miss_exc}"[:300]
            )
        else:
            run.na.add(name)
            run.failed[name] = (
                f"only the base missed the warm cache (the candidate gained it): {miss_exc}"[
                    :300
                ]
            )
    for w in list(live):
        if w.name in run.failed:
            live.remove(w)
    for b in range(chunk):
        for w in live:
            record(run, w, got[(b, w.name)], block + b, first[0] + second[0], emit)


def run_pairs(
    arms: dict[str, Sampler],
    workloads: list[Workload],
    *,
    tol_pct: float = TOL_PCT,
    budget_s: float = 600.0,
    chunk: int = 1,
    emit: Callable[[dict], None] = lambda ev: None,
    clock: Callable[[], float] = time.monotonic,
    reload: Callable[[], None] | None = None,
    residencies: int = RESIDENCIES,
) -> tuple[Run, list[dict]]:
    """Blocks of one sample per workload per arm, the arm order alternating; every ``CHECK_EVERY`` blocks the workloads the interval has
    decided stop; the rest continue to their pair cap or the time budget. Returns the samples and one summary row per workload."""
    run = Run()
    for w in workloads:
        run.pairs[w.name] = {"base": [], "cand": []}
        run.wall[w.name] = {"base": [], "cand": []}
    live = list(workloads)
    t0 = clock()
    block = 0
    # the length of the previous round: a round that cannot finish inside the budget is not started (the job would be killed mid-request, with no result row)
    last = 0.0
    residency, reloaded_at, loading = (
        0,
        0,
        0.0,
    )  # loading: seconds spent restarting servers (not sampling time, not budget)
    while live and clock() - t0 - loading + last < budget_s:
        t_round = clock()
        cap = max(max(RES_MIN, w.max_pairs) for w in live)
        seg = max(
            RES_MIN, -(-cap // residencies)
        )  # blocks one residency lasts: the longest live cell's cap split evenly
        if (
            reload is not None
            and chunk <= 1
            and residency < residencies - 1
            and (
                block - reloaded_at >= seg
                or clock() - t0 - loading >= budget_s * (residency + 1) / residencies
            )
            # the servers restart in reversed order: the load-order bias of one arm alternates, and each residency is one cluster of the interval
        ):
            t_load = clock()
            reload()
            loading += clock() - t_load
            t_round = clock()  # the round's length is its sampling, not the restart
            residency += 1
            reloaded_at = block
        if (
            chunk > 1
            # one resident server at a time: ``chunk`` blocks on one arm, then the same blocks on the other
        ):
            run_chunk(arms, live, run, block, chunk, emit)
            block += chunk
            live = decide(run, live, block, tol_pct, chunk)
            last = clock() - t_round
            continue
        for i, w in enumerate(list(live)):
            for rep in range(reps_per_block(run, w, live)):
                order = (
                    ("base", "cand") if (block + i + rep) % 2 == 0 else ("cand", "base")
                )
                nonce = uuid.uuid4().hex[:10]
                got = {}
                arm = order[0]
                try:
                    for arm in order:
                        got[arm] = arms[arm].sample(w, nonce)
                    record(
                        run,
                        w,
                        got,
                        block,
                        "".join(a[0] for a in order),
                        emit,
                        residency,
                    )
                except (
                    RuntimeError
                ) as exc:  # this workload cannot be measured; the others go on
                    run.failed[w.name] = str(exc)[:300]
                    if isinstance(exc, NotApplicableError):
                        run.na.add(w.name)
                    elif isinstance(exc, InfraSample):
                        run.infra.add(w.name)
                    elif isinstance(exc, CacheMissError):
                        _decide_cache_miss(arms, w, nonce, arm, exc, run)
                    live.remove(w)
                    break
        block += 1
        if block % CHECK_EVERY == 0 or any(
            is_long(w.size) for w in live
        ):  # a long block is minutes: the cap is checked every block
            live = decide(
                run,
                live,
                block,
                tol_pct,
                halved=residencies if reload is not None and chunk <= 1 else 0,
            )
        last = clock() - t_round
    for w in live:
        run.stopped.setdefault(w.name, "time budget")
    rows = []
    for w in workloads:
        p = run.pairs[w.name]
        row = summarize(w, p["base"], p["cand"], tol_pct, chunk, run.res.get(w.name))
        if w.name in run.failed:
            row = {**row, "verdict": "invalid", "why": run.failed[w.name]}
            if w.name in run.na:
                row["na"] = (
                    True  # not applicable to this model: listed, never INCONCLUSIVE
                )
            if w.name in run.cache_lost:
                row["cache_lost"] = True
            if w.name in run.infra:
                row["infra"] = True
        if w.higher_is_better:
            shares = run.copied.get(w.name, [])
            row.update(aggregate(shares))
        row["stopped"] = run.stopped.get(w.name, "")
        wb, wc = run.wall[w.name]["base"], run.wall[w.name]["cand"]
        if wb and wc:
            row["client_wall_delta_pct"] = round(
                statistics.median(deltas_pct(wb, wc)), 2
            )
        if run.prompt_tokens.get(w.name):
            row["prompt_tokens"] = int(statistics.median(run.prompt_tokens[w.name]))
        rows.append(row)
    return run, rows


def overall(rows: list[dict]) -> tuple[str, list[str]]:
    """PASS / FAIL / INCONCLUSIVE and the lines that say why. A drift in the candidate arm alone is the candidate's state growing per
    repeat (FAIL); a drift in both arms (an A/A shows it) or in the base alone is the machine or the protocol, not the change: the cell is
    void (INCONCLUSIVE), never a regression."""
    cand_drift: list[str] = []
    void_drift: list[str] = []
    for r in rows:
        if r["verdict"] != "drift":
            continue
        d = r.get("drift") or {}
        for a, f in d.items():
            line = (
                f"DRIFT {r['metric']}: {a} arm {f['growth_pct']:+.0f}% from the earlier to the later repeats (Spearman {f['rho']:+.2f}, segments {f['segments']}): "
                "state accumulates per repeat in the engine; the verdict is void"
            )
            (cand_drift if set(d) == {"cand"} else void_drift).append(line)
    bad = cand_drift + [
        f"{r['metric']}: {r['worse_pct']:+.1f}% worse (CI of worseness {r['worse_ci_pct']}, {r['n_pairs']} pairs, tolerance {r['tol_pct']}%)"
        for r in rows
        if r["verdict"] == "regression"
    ]
    bad += [f"{r['metric']}: {r['why']}" for r in rows if r.get("cache_lost")]
    if bad:
        return "FAIL", bad
    inv = [
        f"{r['metric']}: not measurable: {r['why']}"
        for r in rows
        if r["verdict"] == "invalid" and not r.get("na") and not r.get("cache_lost")
    ]
    inc = (
        void_drift
        + inv
        + [
            f"{r['metric']}: not decided after {r['n_pairs']} pairs (delta {r.get('delta_pct')}% CI {r.get('ci_pct')}, minimum detectable effect +-{r.get('mde_pct')}%; stopped: {r.get('stopped')})"
            for r in rows
            if r["verdict"] == "inconclusive"
        ]
    )
    if inc:
        return "INCONCLUSIVE", inc
    if rows and all(r.get("na") for r in rows):
        # no cell applies to this model: not a pass, and not a measurement that failed either
        return "N/A", [f"{r['metric']}: {r.get('why', 'not applicable')}" for r in rows]
    if not any(r["verdict"] in ("ok", "improvement") for r in rows):
        return "INCONCLUSIVE", [
            f"nothing measured: {len(rows)} cell(s), none with a paired result"
        ]
    return "PASS", []


REPS_MAX = 8  # a cheap workload takes at most this many pairs per block


def reps_per_block(run: Run, w: Workload, live: list[Workload]) -> int:
    """Pairs of ``w`` in this block. A block samples every live workload once, so one cold 32K TTFT pair (minutes) ran beside one decode pair (seconds):
    12 decode cells of 3 days ended INCONCLUSIVE on the time budget with a single pair. A workload whose measured sample cost is below the costliest live
    one takes proportionally more pairs in the block (up to ``REPS_MAX`` and its pair cap), so the budget is shared by time, not by turns."""

    def cost(x: Workload) -> float | None:
        ws = run.wall.get(x.name, {})
        recent = [v for a in ("base", "cand") for v in ws.get(a, [])[-3:]]
        return statistics.median(recent) if recent else None

    mine, costs = cost(w), [c for c in (cost(x) for x in live) if c]
    if not mine or len(costs) < 2:
        return 1
    have = len(run.pairs[w.name]["base"])
    return max(1, min(REPS_MAX, int(max(costs) / mine), max(1, w.max_pairs - have)))


def _decide_cache_miss(
    arms: dict, w: Workload, nonce: str, failed_arm: str, exc: Exception, run: Run
) -> None:
    """The failed arm missed the warm cache: ask the other arm the same question once. Both miss: not applicable. Candidate only: a regression."""
    other = "base" if failed_arm == "cand" else "cand"
    try:
        arms[other].sample(w, nonce)
        both = False
    except CacheMissError:
        both = True
    except (
        RuntimeError
    ):  # the other arm failed in another way: no verdict about the cache
        return
    if both:
        run.na.add(w.name)
        run.failed[w.name] = f"both arms: {exc}"[:300]
    elif failed_arm == "cand":
        run.cache_lost.add(w.name)
        run.failed[w.name] = (
            f"the candidate lost the warm cache, the base kept it: {exc}"[:300]
        )
    else:
        run.na.add(w.name)
        run.failed[w.name] = (
            f"only the base missed the warm cache (the candidate gained it): {exc}"[
                :300
            ]
        )


class Lazy:
    """An arm whose server is started on ``enter`` and stopped when another arm enters: one model resident at a time (a model too large
    to hold twice). Every start primes the sampler again."""

    _srv: Any
    _sampler: Any

    def __init__(
        self, name: str, start: Callable[[], tuple[object, Sampler]], current: dict
    ):
        self.name, self._start, self._cur, self._srv, self._sampler = (
            name,
            start,
            current,
            None,
            None,
        )

    def enter(self) -> None:
        other = self._cur.get("holder")
        if other is self:
            return
        if other is not None:
            other.release()
        self._srv, self._sampler = self._start()
        self._cur["holder"] = self

    def release(self) -> None:
        if self._srv is not None:
            self._srv.stop()
        self._srv = self._sampler = None
        self._cur["holder"] = None

    def sample(self, w: Workload, nonce: str) -> dict:
        self.enter()
        return cast("dict[str, Any]", self._sampler.sample(w, nonce))


def residency_nonce(run_id: str, start_index: int) -> str:
    """The nonce of a server residency's warm / prefix prompts, the same for both arms. A per-arm random nonce changed the prompt's token count
    (digits and letters of a hex string tokenise to 4-8 tokens), so the warm prompt's length against the engine's 64-aligned checkpoint grid, and
    with it the number of 64-token tail pieces prefilled (27B: +50 ms each), differed between the arms for a whole residency: an A/A showed
    ttft_prefix@8k medians 145 vs 195 ms and ttft_warm@8k 20 vs 27 ms (per-residency sd 13-18 %, the 40 % INCONCLUSIVE A/A cells)."""
    return hashlib.sha1(f"{run_id}:{start_index}".encode()).hexdigest()[:8]


def worker(spec: dict, emit: Callable[[dict], None], *, server_factory=None) -> None:
    """The queue job: both arms' servers (resident together, or one at a time when ``spec["resident"]`` is false), the paired blocks, one
    ``result`` event with the rows and the verdict. ``spec``: model_dir, arms [{name, tree, env, proc_env, python}], workloads, tol_pct,
    budget_s, run_id, log_dir, resident, chunk."""
    from pathlib import Path

    from .session import SESSION_ENV
    from .target import Server

    set_heartbeat(emit)
    set_deadline(spec.get("job_timeout_s"))
    factory = server_factory or Server
    check_workloads(spec["workloads"])
    workloads = [Workload(**w) for w in spec["workloads"]]
    arms_spec = {a["name"]: a for a in spec["arms"]}
    servers: list = []
    started = [0]  # server starts so far: every start has its own log file
    per_arm: dict[
        str, int
        # starts of each arm: the n-th start of both arms is one residency and shares its nonce
    ] = {}

    def start(name: str):
        a = arms_spec[name]
        started[0] += 1
        per_arm[name] = per_arm.get(name, 0) + 1
        # the stage's own server logs: --engaged-stage reads them
        stage_tag = f"{spec['log_stage']}_" if spec.get("log_stage") else ""
        log = (
            Path(spec["log_dir"])
            / f"{spec['run_id']}_{stage_tag}{name}_{started[0]}.log"
        )
        srv = factory(
            Path(spec["model_dir"]),
            SESSION_ENV | dict(a.get("env") or {}),
            log,
            tree=Path(a["tree"]) if a.get("tree") else None,
            proc_env=a.get("proc_env") or {},
            python=a.get("python"),
        )
        servers.append(srv)
        t0 = time.monotonic()
        srv.wait_ready()
        emit(
            {
                "t": "arm",
                "arm": name,
                "load_s": round(time.monotonic() - t0, 2),
                "settings": getattr(srv, "effective", None),
            }
        )
        return srv, Sampler(
            srv.client(),
            srv.model_id,
            workloads,
            int(spec.get("decode_tokens", 128)),
            agent_bodies(spec.get("bodies_dir")),
            nonce=residency_nonce(str(spec.get("run_id", "")), per_arm[name]),
            log_path=log,
            pipelinable=bool(spec.get("pipelinable", False)),
            arm=name,
        )

    arms: dict
    try:
        if spec.get("resident", True):
            arms = {}
            for name in ("base", "cand"):
                arms[name] = start(name)[1]
            chunk = 1
            order = ["base", "cand"]

            def reload_both() -> None:
                """Stop both servers and start them again in the reverse of the previous order."""
                for srv in list(servers):
                    with contextlib.suppress(Exception):
                        srv.stop()
                servers.clear()
                order.reverse()
                for name in order:
                    arms[name] = start(name)[1]
                emit({"t": "reload", "order": list(order)})

            reload = reload_both if spec.get("reload_half", True) else None
        else:
            reload = None
            cur: dict = {}
            arms = {
                n: Lazy(
                    n,
                    cast("Callable[[], tuple[object, Sampler]]", lambda n=n: start(n)),
                    cur,
                )
                for n in ("base", "cand")
            }
            chunk = int(spec.get("chunk", 6))
        emit(
            {
                "t": "plan",
                "chunk": chunk,
                "budget_s": spec.get("budget_s"),
                "resident": bool(spec.get("resident", True)),
            }
        )
        run, rows = run_pairs(
            arms,
            workloads,
            tol_pct=float(spec.get("tol_pct", TOL_PCT)),
            budget_s=float(spec.get("budget_s", 600)),
            chunk=chunk,
            emit=emit,
            reload=reload,
            residencies=int(spec.get("residencies", RESIDENCIES)),
        )
        verdict, why = overall(rows)
        emit(
            {
                "t": "result",
                "rows": rows,
                "verdict": verdict,
                "why": why,
                "resident": bool(spec.get("resident", True)),
                "pipelined": pipe_summary(),
            }
        )
    finally:
        set_heartbeat(None)
        set_deadline(None)
        for s in servers:
            with contextlib.suppress(Exception):  # a server that is already gone
                s.stop()


def rows_from_events(
    events: Iterable[dict],
    workloads: Iterable[Workload],
    tol_pct: float = TOL_PCT,
    group: int = 1,
) -> tuple[list[dict], list[str]]:
    """Summary rows rebuilt from the ``pair`` events of a worker that ended before its ``result`` row (killed by the budget or a stall):
    the pairs it measured are a partial measurement, never a verdict. Returns the rows and the INCONCLUSIVE lines."""
    ws = {w.name: w for w in workloads}
    pairs: dict[str, dict[str, list[float]]] = {n: {"base": [], "cand": []} for n in ws}
    res: dict[str, list[int]] = {n: [] for n in ws}
    for e in events:
        if e.get("t") == "pair" and e.get("workload") in pairs:
            pairs[e["workload"]]["base"].append(float(e["base"]))
            pairs[e["workload"]]["cand"].append(float(e["cand"]))
            res[e["workload"]].append(int(e.get("residency") or 0))
    rows = [
        summarize(w, pairs[n]["base"], pairs[n]["cand"], tol_pct, group, res[n])
        for n, w in ws.items()
        if pairs[n]["base"]
    ]
    rows = [
        {
            **r,
            "verdict": "inconclusive"
            if r["verdict"] in ("ok", "improvement", "regression")
            else r["verdict"],
            "partial": True,
        }
        for r in rows
    ]
    return rows, [
        f"{r['metric']}: partial, {r['n_pairs']} pairs before the job ended (delta {r.get('delta_pct')}%, CI {r.get('ci_pct')})"
        for r in rows
    ]
