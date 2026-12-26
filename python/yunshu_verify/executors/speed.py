"""``speed``: TTFT and decode speed measured inside a session, as numbers with their noise and the checks that make them mean something.

A session's prompt-cold request equals a fresh process's first request (the ``cold-ab`` measurement on 27B: TTFT within
2 %, identical tokens), so these cells run in the one loaded session instead of one process per variant. Rules that keep a
number honest:

* the first request of every cell is a warm-up and is discarded;
* a cold request carries a fresh nonce prefix and must report ``cached_tokens == 0``; a warm one repeats a prompt and must
  report ``cached_tokens > 0`` when the card claims a prefix cache (so a cache that never hits cannot hide in a fast number);
* the spread of the repeats (half the range over the median) is the noise; above ``max_noise`` the cell adds repeats up to
  ``max_reps`` and, still noisy, is INCONCLUSIVE, never PASS;
* a generation that stops before ``min_tokens`` cannot measure a decode rate: the cell is INFRA (``TooFewTokens``, the model stopped), not a FAIL;
* the cell is ``timing = true``: a job the queue latched as contended turns its PASS into INCONCLUSIVE.

``mode = "ttft"``: for each size in ``tokens`` (a token target: the notes are fitted to it with the served model's own count,
``/v1/messages/count_tokens``, and the size is labelled with the measured count, ``32k``), cold TTFT then warm TTFT. The older
``facts`` form (a number of reference facts) is kept for the cells that name it. ``mode = "decode"``: decode tokens/s of one long generation. ``mode = "concurrent"``: ``n`` streams at once,
total tokens per second of wall time next to the solo rate. ``mode = "interleave"``: prefill against decode under concurrent load
(``decoders`` long generations run; a short probe request, then a ``long_tokens`` cold prompt arrive while they decode; a
fair-split phase ends one of ``n`` equal streams early): the probe's TTFT and the long prompt's TTFT against their solo values,
the longest silence of any decoding stream while the long prompt prefills, and each remaining stream's rate before and after a peer ends.

    [cell.speed_ttft]
    kind = "speed"
    mode = "ttft"
    facts = [60, 240]
    reps = 3
    timing = true
"""

from __future__ import annotations

import concurrent.futures as cf
import statistics
import time
import uuid
from typing import cast

from ..copied import aggregate, measure
from ..spec import Cell
from ..tokensize import fit, fmt_tokens
from . import Ctx, Fail, Outcome, TooFewTokens, register
from . import _wire as w
from .identity import facts, notes_text

MODES = ("ttft", "decode", "concurrent", "followup", "interleave")
DEFAULT_NOISE = 0.10
COUNT_PROMPT = "Count upward from 1, writing each number followed by a space, and keep counting without stopping."


def _sizes_ok(p: dict) -> bool:
    if "tokens" in p:
        return (
            isinstance(p["tokens"], list)
            and bool(p["tokens"])
            and all(isinstance(x, int) and x >= 64 for x in p["tokens"])
        )
    return (
        isinstance(p.get("facts"), list)
        and bool(p.get("facts"))
        and all(isinstance(x, int) and x >= 10 for x in p["facts"])
    )


def sized_notes(count, p: dict) -> list[tuple[str, int, str]]:
    """(label, n_facts, text) per size. ``tokens`` (the form ``--ctx`` sets too, and it wins over ``facts``) are token targets fitted with
    ``count(text) -> tokens`` (the served tokenizer); the label is the measured count rounded (``32k``). ``facts`` keep the notes as they
    are, labelled by the fact count as before."""
    if "tokens" in p:
        out = []
        for t in p["tokens"]:
            n, text, _toks = fit(int(t), count, notes_text)
            out.append(
                (fmt_tokens(int(t)), n, text)
            )  # the target labels the metric, as in pairedspeed
        return out
    return [(str(n), n, notes_text(n)) for n in p["facts"]]


def _decode_text(ctx: Ctx, k: dict) -> str:
    """The prompt of one decode prompt: its text, or its notes (``tokens``: fitted to the target with the served count) plus its ask."""
    if "text" in k:
        return cast("str", k["text"])
    notes = (
        fit(int(k["tokens"]), _counter(ctx), facts)[1]
        if "tokens" in k
        else facts(k["facts"])
    )
    return cast("str", notes + "\n" + k.get("ask", COUNT_PROMPT))


def _counter(ctx: Ctx):
    def count(text: str) -> int:
        body = {
            "model": ctx.vars["model"],
            "messages": [{"role": "user", "content": text}],
        }
        r = ctx.client.post(
            "/v1/messages/count_tokens", json=body, timeout=600
        )  # a 128K prompt is counted in one request
        if r.status_code != 200:
            raise Fail(
                f"POST /v1/messages/count_tokens -> {r.status_code}: {r.text[:120]}"
            )
        return int(r.json()["input_tokens"])

    return count


def validate(cell: Cell) -> None:
    p = cell.params
    if p.get("mode") not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not cell.timing:
        raise ValueError(
            "a speed cell must be timing = true (a contended job must not pass it)"
        )
    if p["mode"] == "ttft" and not _sizes_ok(p):
        raise ValueError(
            "ttft needs `tokens` (a non-empty list of token targets >= 64) or `facts` (integers >= 10)"
        )
    if p["mode"] == "followup" and not _sizes_ok(p):
        raise ValueError(
            "followup needs `tokens` (a non-empty list of token targets >= 64) or `facts` (integers >= 10)"
        )
    if (
        p["mode"] == "decode"
        and "prompts" in p
        and not (
            isinstance(p["prompts"], list)
            and p["prompts"]
            and all(
                k.get("name") and sum(x in k for x in ("text", "facts", "tokens")) == 1
                for k in p["prompts"]
            )
        )
    ):
        raise ValueError(
            "decode `prompts` is a non-empty list of {name, text | facts | tokens (+ ask)}"
        )
    if "reps" in p and not (isinstance(p["reps"], int) and 2 <= p["reps"] <= 10):
        raise ValueError("reps must be an integer between 2 and 10")
    if (
        p["mode"] == "concurrent"
        and "facts" in p
        and not (isinstance(p["facts"], int) and p["facts"] >= 10)
    ):
        raise ValueError(
            "concurrent `facts` is an integer >= 10 (the context of every stream)"
        )
    if p["mode"] == "concurrent" and not (
        isinstance(p.get("n"), int) and 2 <= p["n"] <= 16
    ):
        raise ValueError("concurrent needs n between 2 and 16")


def noise(values: list[float]) -> float:
    """Relative spread: half the range over the median (0 for one sample)."""
    med = statistics.median(values)
    return (max(values) - min(values)) / 2 / med if med else 0.0


def repeat(fn, reps: int, max_reps: int, max_noise: float, key: str):
    """Run ``fn`` ``reps`` times (more while noisy, up to ``max_reps``); returns (results, relative noise of ``key``)."""
    res = [fn() for _ in range(reps)]
    while noise([r[key] for r in res]) > max_noise and len(res) < max_reps:
        res.append(fn())
    return res, noise([r[key] for r in res])


def metric(
    name: str,
    vals: list[float],
    unit: str,
    nz: float,
    ctx: int | None = None,
    kind: str = "timing",
    size: int | str | None = None,
    cached: int | None = None,
) -> dict:
    row = {
        "name": name,
        "value": round(statistics.median(vals), 4),
        "unit": unit,
        "n": len(vals),
        "noise": round(nz, 4),
        "kind": kind,
    }
    row = {**row, "ctx": ctx} if ctx else row
    # a warm TTFT is only a cache restore if the cache served the same prefix every time
    row = {**row, "cached_tokens": cached} if cached is not None else row
    return {**row, "size": size} if size else row


def _ttft(cell: Cell, ctx: Ctx) -> Outcome:
    p = cell.params
    reps, max_reps, mx_noise = (
        int(p.get("reps", 3)),
        int(p.get("max_reps", 5)),
        float(p.get("max_noise", DEFAULT_NOISE)),
    )
    claims = bool(
        ((w.card(ctx).get("yunshu") or {}).get("prefix_cache") or {}).get("supported")
    )
    m, client = ctx.vars["model"], ctx.client
    metrics, noisy, bad = [], [], []
    w.timed_stream(
        client, m, "Say hello in one short sentence.", 8
    )  # warm-up, discarded
    for label, _n, text in sized_notes(_counter(ctx), p):

        def cold(text=text):
            return w.timed_stream(
                client,
                m,
                f"[session {uuid.uuid4().hex[:12]}] {text}",
                int(p.get("max_tokens", 8)),
            )

        c_res, c_noise = repeat(cold, reps, max_reps, mx_noise, "ttft_s")
        toks = c_res[0]["prompt_tokens"]
        if any(r["cached"] for r in c_res):
            bad.append(
                f"{label}: a nonce-prefixed request reported cached_tokens > 0, so it was not cold"
            )
        warm_prompt = f"[session {uuid.uuid4().hex[:12]}] {text}"
        w.timed_stream(client, m, warm_prompt, 8)  # fills the cache; not measured
        h_res, h_noise = repeat(
            lambda wp=warm_prompt: w.timed_stream(
                client, m, wp, int(p.get("max_tokens", 8))
            ),
            reps,
            max_reps,
            mx_noise,
            "ttft_s",
        )
        if claims and not all(r["cached"] > 0 for r in h_res):
            bad.append(
                f"{label}: the card claims a prefix cache but a repeated prompt reported cached_tokens 0"
            )
        cold_med, warm_med = (
            statistics.median(r["ttft_s"] for r in c_res),
            statistics.median(r["ttft_s"] for r in h_res),
        )
        if claims and warm_med >= cold_med:
            bad.append(
                f"{label}: warm TTFT {warm_med:.3f} s is not below cold TTFT {cold_med:.3f} s"
            )
        noisy += [
            f"{label} {k}"
            for k, nz in (("cold", c_noise), ("warm", h_noise))
            if nz > mx_noise
        ]
        metrics += [metric("ttft_cold_s", [r["ttft_s"] for r in c_res], "s", c_noise, toks, size=label),
                    metric("ttft_warm_s", [r["ttft_s"] for r in h_res], "s", h_noise, toks, size=label, cached=int(statistics.median(r["cached"] for r in h_res)))]  # fmt: skip
    return _verdict(bad, noisy, metrics, mx_noise)


def _decode(cell: Cell, ctx: Ctx) -> Outcome:
    p = cell.params
    reps, max_reps, mx_noise = (
        int(p.get("reps", 3)),
        int(p.get("max_reps", 5)),
        float(p.get("max_noise", DEFAULT_NOISE)),
    )
    mx, floor = int(p.get("max_tokens", 160)), int(p.get("min_tokens", 120))
    m, client = ctx.vars["model"], ctx.client
    # `prompts` = [{name, text | facts + ask}]: one decode rate per prompt (metric decode_tps_<name>); without it the counting prompt
    kinds = [
        {"name": k["name"], "text": _decode_text(ctx, k)}
        for k in (p.get("prompts") or [{"name": "", "text": COUNT_PROMPT}])
    ]
    w.timed_stream(client, m, COUNT_PROMPT, 16)  # warm-up, discarded
    spec: dict[
        str, dict
    ] = {}  # speculation counters per prompt, summed over every measured response

    def one(pname: str, text: str):
        r = w.timed_stream(client, m, f"[session {uuid.uuid4().hex[:12]}] {text}", mx)
        if len(r["tokens"]) < floor:
            raise TooFewTokens(
                f"too few tokens: the model stopped after {len(r['tokens'])} tokens (< {floor}): no decode rate can be measured"
            )
        if r["decode_tps"] <= 0:
            raise Fail(
                "the tokens arrived in one piece: no decode rate can be measured"
            )
        spec[pname] = w.spec_sum(spec.get(pname, w.spec_sum()), r["spec"])
        return r

    metrics, noisy = [], []
    copied = {}
    for kd in kinds:
        res, nz = repeat(
            lambda k=kd: one(k["name"], k["text"]),
            reps,
            max_reps,
            mx_noise,
            "decode_tps",
        )
        copy_rows = [
            measure(
                r.get("prompt"),
                r.get("text"),
                prompt_ids=r.get("prompt_ids"),
                reply_ids=r.get("reply_ids"),
                model=str(ctx.vars.get("model_dir") or m),
            )
            for r in res
        ]
        copy_result = aggregate(copy_rows)
        copied[kd["name"] or "default"] = copy_result
        name = f"decode_tps_{kd['name']}" if kd["name"] else "decode_tps"
        metrics.append(
            {**metric(name, [r["decode_tps"] for r in res], "tok/s", nz), **copy_result}
        )
        if nz > mx_noise:
            noisy.append(name)
    return _verdict([], noisy, metrics, mx_noise, {"spec": spec, "copied": copied})


# a decode rate needs a long reply (a short answer stopped at 48 tokens)
FOLLOWUP_ASK = "Now write a long, detailed story that uses as many of the ledger volumes above as you can. Do not stop early."


def _followup(cell: Cell, ctx: Ctx) -> Outcome:
    """The next turn of a conversation: turn 1 cold, then the reply and a new question. The follow-up must hit the cache the reply left
    (``cached_tokens > 0`` when the card claims a prefix cache); its TTFT and decode rate are the metrics. ``think_s`` waits between the turns
    (the next-turn rehearsal needs idle time)."""
    p = cell.params
    reps, max_reps, mx_noise = (
        int(p.get("reps", 3)),
        int(p.get("max_reps", 5)),
        float(p.get("max_noise", DEFAULT_NOISE)),
    )
    mx1, mx2, floor = (
        int(p.get("turn1_tokens", 64)),
        int(p.get("max_tokens", 160)),
        int(p.get("min_tokens", 100)),
    )
    think = float(p.get("think_s", 0))
    claims = bool(
        ((w.card(ctx).get("yunshu") or {}).get("prefix_cache") or {}).get("supported")
    )
    m, client = ctx.vars["model"], ctx.client
    w.timed_stream(
        client, m, "Say hello in one short sentence.", 8
    )  # warm-up, discarded
    metrics, noisy, bad = [], [], []
    for label, _n, text in sized_notes(_counter(ctx), p):

        def one(text=text):
            first = f"[session {uuid.uuid4().hex[:12]}] {text}"
            t1 = w.timed_stream(client, m, first, mx1)
            if think:
                time.sleep(think)
            msgs = [
                {"role": "user", "content": first},
                {"role": "assistant", "content": t1["text"]},
                {"role": "user", "content": FOLLOWUP_ASK},
            ]
            t2 = w.timed_stream(client, m, "", mx2, messages=msgs)
            if len(t2["tokens"]) < floor:
                raise TooFewTokens(
                    f"too few tokens: the model stopped the follow-up after {len(t2['tokens'])} tokens (< {floor}): no decode rate can be measured"
                )
            return {
                "ttft_s": t2["ttft_s"],
                "decode_tps": t2["decode_tps"],
                "cached": t2["cached"],
                "prompt_tokens": t2["prompt_tokens"],
            }

        res, nz = repeat(one, reps, max_reps, mx_noise, "ttft_s")
        if claims and not all(r["cached"] > 0 for r in res):
            bad.append(
                f"{label}: the card claims a prefix cache but a follow-up reported cached_tokens 0"
            )
        dn = noise([r["decode_tps"] for r in res])
        noisy += [
            f"{label} {k}"
            for k, v in (("followup ttft", nz), ("followup decode", dn))
            if v > mx_noise
        ]
        metrics += [
            metric(
                "ttft_followup_s",
                [r["ttft_s"] for r in res],
                "s",
                nz,
                res[0]["prompt_tokens"],
                size=label,
            ),
            metric(
                "decode_followup_tps",
                [r["decode_tps"] for r in res],
                "tok/s",
                dn,
                res[0]["prompt_tokens"],
                size=label,
            ),
        ]
    return _verdict(bad, noisy, metrics, mx_noise)


def _concurrent(cell: Cell, ctx: Ctx) -> Outcome:
    p = cell.params
    n, mx, floor = (
        int(p["n"]),
        int(p.get("max_tokens", 128)),
        int(p.get("min_tokens", 96)),
    )
    m, client = ctx.vars["model"], ctx.client
    w.timed_stream(client, m, COUNT_PROMPT, 16)  # warm-up, discarded
    if p.get(
        "facts"
    ):  # sub-agents with long contexts: every stream has its own cold prefix
        ask = "Write a very long, detailed story that uses as many of the ledger volumes above as you can. Do not stop early."

        def body() -> str:
            return (
                f"[session {uuid.uuid4().hex[:12]}] "
                + facts(int(p["facts"]))
                + "\n"
                + ask
            )

        prompts = [body() for _ in range(n)]
        solo = w.timed_stream(client, m, body(), mx)
    else:
        prompts = [
            f"[session {uuid.uuid4().hex[:12]}] {COUNT_PROMPT}" for _ in range(n)
        ]
        solo = w.timed_stream(client, m, prompts[0], mx)
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=n) as pool:
        both = list(pool.map(lambda q: w.timed_stream(client, m, q, mx), prompts))
    wall = time.monotonic() - t0
    short = [len(r["tokens"]) for r in [solo, *both] if len(r["tokens"]) < floor]
    if short:
        raise TooFewTokens(
            f"too few tokens: the model stopped a stream after {short[0]} tokens (< {floor}): throughput is not comparable"
        )
    total = sum(len(r["tokens"]) for r in both)
    metrics = [
        metric("solo_decode_tps", [solo["decode_tps"]], "tok/s", 0.0),
        metric(f"conc{n}_throughput_tps", [total / wall], "tok/s", 0.0),
        metric(f"conc{n}_per_stream_tps", [r["decode_tps"] for r in both], "tok/s", noise([r["decode_tps"] for r in both])),
        metric(f"conc{n}_ttft_s", [r["ttft_s"] for r in both], "s", noise([r["ttft_s"] for r in both])),
    ]  # fmt: skip
    return Outcome(
        metrics=metrics,
        evidence={"streams": n, "tokens": total, "wall_s": round(wall, 2)},
    )


long_reply_prompt = "Write a very long, detailed story, at least five thousand words, about a journey across a continent. Describe every day of it. Do not stop early."


def _rate(stamps: list[tuple[float, int]], a: float, b: float) -> float | None:
    """Tokens per second a stream delivered between monotonic times ``a`` and ``b`` (None: no sample on both sides)."""
    if b <= a:
        return None
    before = [x for x in stamps if x[0] <= a]
    after = [x for x in stamps if x[0] >= b]
    if not before or not after:
        return None
    (ta, na), (tb, nb) = before[-1], after[0]
    return (nb - na) / (tb - ta) if tb > ta else None


def _max_gap(stamps: list[tuple[float, int]], a: float, b: float) -> float:
    """The longest silence of a stream that overlaps the window [a, b]."""
    ts = [x[0] for x in stamps]
    gaps = [y - x for x, y in zip(ts, ts[1:], strict=False) if y > a and x < b]
    return max(gaps, default=0.0)


def _interleave(cell: Cell, ctx: Ctx) -> Outcome:
    """Prefill interleaving under decode load: no new request waits behind a whole decode, a long prefill does not freeze the
    decoding streams, and the streams share the decode speed evenly and recover it when a peer ends."""
    p = cell.params
    nd, dtok = int(p.get("decoders", 7)), int(p.get("decode_tokens", 600))
    long_t, probe_t = int(p.get("long_tokens", 16384)), int(p.get("probe_tokens", 256))
    m, client = ctx.vars["model"], ctx.client
    count = _counter(ctx)
    long_text = sized_notes(count, {"tokens": [long_t]})[0][2]
    probe_text = sized_notes(count, {"tokens": [probe_t]})[0][2]

    def nonce(text: str) -> str:
        return f"[session {uuid.uuid4().hex[:12]}] {text}"

    w.timed_stream(client, m, COUNT_PROMPT, 16)  # warm-up, discarded
    solo_probe = statistics.median(
        w.timed_stream(client, m, nonce(probe_text), 8)["ttft_s"] for _ in range(3)
    )
    solo_long = w.timed_stream(client, m, nonce(long_text), 8)["ttft_s"]
    metrics = [
        metric("probe_ttft_solo_s", [solo_probe], "s", 0.0, probe_t),
        metric("long_ttft_solo_s", [solo_long], "s", 0.0, long_t),
    ]
    evidence: dict = {"decoders": nd, "decode_tokens": dtok}
    bad: list[str] = []
    notes: list[str] = []
    settle = float(p.get("settle_s", 3.0))
    with cf.ThreadPoolExecutor(max_workers=nd + 4) as pool:
        t_start = time.monotonic()
        dec = [
            pool.submit(w.timed_stream, client, m, nonce(long_reply_prompt), dtok)
            for _ in range(nd)
        ]
        time.sleep(settle)
        probes = []
        for _ in range(3):
            probes.append(w.timed_stream(client, m, nonce(probe_text), 8)["ttft_s"])
        t_long = time.monotonic()
        long_r = pool.submit(w.timed_stream, client, m, nonce(long_text), 8).result()
        t_long_first = long_r["t0"] + long_r["ttft_s"]
        done = [f.result() for f in dec]
    loaded_probe = statistics.median(probes)
    metrics += [
        metric("probe_ttft_loaded_s", probes, "s", noise(probes), probe_t),
        metric("probe_ttft_ratio", [loaded_probe / solo_probe], "x", 0.0),
        metric("long_ttft_loaded_s", [long_r["ttft_s"]], "s", 0.0, long_t),
        metric("long_ttft_ratio", [long_r["ttft_s"] / solo_long], "x", 0.0),
    ]
    still = [d for d in done if d["stamps"] and d["stamps"][-1][0] > t_long_first]
    if len(still) < nd:
        notes.append(
            f"{nd - len(still)} of {nd} decoders ended before the long prompt's first token (raise decode_tokens): the gap is not measured on them"
        )
    if still:
        gaps = [_max_gap(d["stamps"], t_long, t_long_first) for d in still]
        before = [_rate(d["stamps"], t_start + settle, t_long) for d in still]
        during = [_rate(d["stamps"], t_long, t_long_first) for d in still]
        metrics.append(
            metric("decoder_max_gap_during_long_prefill_s", [max(gaps)], "s", 0.0)
        )
        for name, vals in (
            ("decoder_tps_before_long", before),
            ("decoder_tps_during_long", during),
        ):
            got = [v for v in vals if v is not None]
            if got:
                metrics.append(metric(name, got, "tok/s", noise(got)))
    evidence["probe_ttft_loaded_s"] = [round(x, 3) for x in probes]
    for key, limit_name in (
        ("probe_ttft_ratio", "max_probe_ttft_ratio"),
        ("decoder_max_gap_during_long_prefill_s", "max_gap_s"),
    ):
        limit = p.get(limit_name)
        value = next((r["value"] for r in metrics if r["name"] == key), None)
        if limit is not None and value is not None and value > float(limit):
            bad.append(f"{key} {value} is above {limit_name} {limit}")
    # fair split and recovery: n equal streams, one of them ends early
    n_fair, short_n = int(p.get("fair_streams", 8)), int(p.get("fair_short_tokens", 80))
    ftok = int(p.get("fair_tokens", 300))
    with cf.ThreadPoolExecutor(max_workers=n_fair) as pool:
        futs = [
            pool.submit(
                w.timed_stream,
                client,
                m,
                nonce(long_reply_prompt),
                short_n if i == 0 else ftok,
            )
            for i in range(n_fair)
        ]
        fair = [f.result() for f in futs]
    ends = fair[0]["stamps"][-1][0]
    rest = fair[1:]
    spreads = [r["decode_tps"] for r in rest]
    span = float(p.get("recovery_window_s", 3.0))
    pre = [_rate(r["stamps"], ends - span, ends) for r in rest]
    post = [_rate(r["stamps"], ends, ends + span) for r in rest]
    pre_ok = [x for x in pre if x is not None]
    post_ok = [x for x in post if x is not None]
    if pre_ok and post_ok:
        gain = statistics.mean(post_ok) / statistics.mean(pre_ok)
        metrics += [
            metric("fair_tps_before_peer_ends", pre_ok, "tok/s", noise(pre_ok)),
            metric("fair_tps_after_peer_ends", post_ok, "tok/s", noise(post_ok)),
            metric("fair_recovery_ratio", [gain], "x", 0.0),
        ]
    else:
        notes.append(
            "fair phase: the surviving streams ended inside the recovery window (raise fair_tokens)"
        )
    if spreads:
        metrics.append(metric("fair_per_stream_tps", spreads, "tok/s", noise(spreads)))
        metrics.append(
            metric(
                "fair_min_over_median",
                [min(spreads) / statistics.median(spreads)],
                "x",
                0.0,
            )
        )
    hol = int(p.get("hol_long_tokens", 0))
    if hol:
        # head-of-line: a long cold prompt is prefilling when several short prompts arrive together
        hol_text = sized_notes(count, {"tokens": [hol]})[0][2]
        short_text = sized_notes(
            count, {"tokens": [int(p.get("hol_short_tokens", 1024))]}
        )[0][2]
        n_short = int(p.get("hol_shorts", 7))
        with cf.ThreadPoolExecutor(max_workers=n_short + 1) as pool:
            long_f = pool.submit(w.timed_stream, client, m, nonce(hol_text), 8)
            time.sleep(float(p.get("hol_delay_s", 5.0)))
            t_in = time.monotonic()
            shorts = [
                pool.submit(w.timed_stream, client, m, nonce(short_text), 8)
                for _ in range(n_short)
            ]
            waits = [f.result()["ttft_s"] for f in shorts]
            long_r2 = long_f.result()
        t_long_end = long_r2["t0"] + long_r2["ttft_s"]
        metrics += [
            metric("hol_short_ttft_max_s", [max(waits)], "s", 0.0),
            metric("hol_short_ttft_median_s", waits, "s", noise(waits)),
            metric("hol_long_ttft_s", [long_r2["ttft_s"]], "s", 0.0, hol),
        ]
        evidence["hol_shorts_arrived_before_long_first_token"] = t_in < t_long_end
        evidence["hol_short_ttft_s"] = sorted(round(x, 2) for x in waits)
        limit = p.get("max_hol_short_ttft_s")
        if limit is not None and max(waits) > float(limit):
            bad.append(
                f"hol_short_ttft_max_s {max(waits):.2f} is above max_hol_short_ttft_s {limit}"
            )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(metrics=metrics, evidence={**evidence, "notes": notes})


def _verdict(
    bad: list[str],
    noisy: list[str],
    metrics: list[dict],
    max_noise: float,
    evidence: dict | None = None,
) -> Outcome:
    if bad:
        raise Fail("; ".join(bad))
    if noisy:
        return Outcome(
            "INCONCLUSIVE",
            [
                f"noise above {max_noise:.0%} after the extra repeats: {', '.join(noisy)}"
            ],
            metrics,
            evidence=evidence or {},
        )
    return Outcome(metrics=metrics, evidence=evidence or {})


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    return {
        "ttft": _ttft,
        "decode": _decode,
        "concurrent": _concurrent,
        "followup": _followup,
        "interleave": _interleave,
    }[cell.params["mode"]](cell, ctx)


register("speed", run, validate)
