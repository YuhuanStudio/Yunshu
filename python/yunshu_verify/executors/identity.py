"""``identity``: the same greedy request gives the same tokens however the server reaches the answer.

``mode = "apc"``: a prefix-cache hit equals a cold prefill. With a unique prefix (a per-session nonce), cold ->
repeat (full hit) -> same prefix with a new suffix (partial hit) -> cache cleared -> the new suffix cold again. The
repeat and the partial hit must equal the cold runs token for token. Engagement is proven by the server's own
``cached_tokens`` (0 on a cold request; above 0 on a hit when the card claims a prefix cache, and 0 again when it
claims none), so a cache that silently never hits cannot pass.

``mode = "apc_isolation"`` (F20): requests that share a system prompt and a tools block but differ in the user turn, and the same
user turn under a changed tool order, never see each other's cache: every answer served after the cache is warm must equal that
request's own cold answer, and a changed tool order must not be answered from the old order's entry.

``mode = "concurrent"``: ``n`` different requests run one after another, then all at once; every answer must be
identical to its solo answer (the cache is cleared before each pass so both start cold). ``stagger_s`` starts request i
after i * stagger_s seconds (a row joins a decode already running); ``ramp`` gives request i ``max_tokens + i * ramp`` tokens (rows
leave at different steps); ``span`` is the characters of context added per request (default 300, so contexts differ).

The shared prefix is longer than a hybrid model's 2048-token checkpoint grid, so a partial hit is expected to engage.
Tokens are compared as the token strings the server reports with ``logprobs``; the largest logprob difference is
recorded as a metric.

    [cell.apc_hit_equals_cold]
    kind = "identity"
    mode = "apc"
    max_tokens = 24
"""

from __future__ import annotations

import concurrent.futures as cf
import math
import time

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w

MODES = ("apc", "apc_split", "apc_media", "apc_seeded", "apc_isolation", "concurrent")


def facts(n: int) -> str:
    return "Reference notes. " + " ".join(
        f"Fact {i}: the archive shelf {i} holds ledger volume {i * 7 + 3}."
        for i in range(1, n + 1)
    )


QUESTION = "\nQuestion: which ledger volume is on shelf 12?"


def notes_text(n: int) -> str:
    """The notes of ``n`` facts with the question the TTFT samples ask about them."""
    return facts(n) + QUESTION


FILLER = facts(60)  # short prompts (concurrency)
# A hybrid model snapshots its prefix state every 2048 tokens, so a prefix is only reusable once it is longer than that grid;
# 240 facts are about 3.4k tokens, which also exceeds a plain-attention cache's block size by far.
LONG_PREFIX = facts(240)


def validate(cell: Cell) -> None:
    p = cell.params
    if p.get("mode") not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if p.get("media", "image") not in ("image", "video", "video_frames"):
        raise ValueError('media must be "image", "video" or "video_frames"')
    if "n" in p and not (isinstance(p["n"], int) and 2 <= p["n"] <= 32):
        raise ValueError("n must be an integer between 2 and 32")
    if "temperature" in p and not (
        isinstance(p["temperature"], (int, float)) and 0 < p["temperature"] <= 2
    ):
        raise ValueError("temperature must be a number in (0, 2] (omit it for greedy)")
    for key, kind in (
        ("stagger_s", (int, float)),
        ("ramp", int),
        ("span", int),
        ("seed_base", int),
    ):
        if key in p and (not isinstance(p[key], kind) or p[key] < 0):
            raise ValueError(f"{key} must be a non-negative number")


def clear_cache(ctx: Ctx) -> bool:
    """Clear the resident prefix cache; False when the engine has nothing the route can clear (the text path)."""
    r = ctx.client.post("/v1/yunshu/cache/clear")
    if r.status_code != 200:
        raise Fail(f"POST /v1/yunshu/cache/clear -> {r.status_code}: {r.text[:120]}")
    return bool(r.json().get("models"))


def clear_all_tiers(ctx: Ctx, tries: int = 5) -> bool:
    """Empty every prefix-cache tier (RAM, warm, SSD) through the console's admin route, so the next request is cold.

    Write-behind persistence can still be writing an entry when the clear arrives (reported as ``busy``), so the clear
    repeats until nothing was busy. Falls back to the RAM-only clear when the route does not exist."""
    for _ in range(tries):
        r = ctx.client.post("/v1/yunshu/cache/tiers/clear", json={})
        if r.status_code == 404:
            return clear_cache(ctx)
        if r.status_code != 200:
            raise Fail(
                f"POST /v1/yunshu/cache/tiers/clear -> {r.status_code}: {r.text[:120]}"
            )
        cleared = r.json().get("cleared") or []
        if not any(c.get("busy") for c in cleared):
            return bool(cleared)
        time.sleep(0.5)
    return bool(cleared)


def gen(ctx: Ctx, prompt: str, mx: int, extra: dict) -> w.Gen:
    return w.chat(
        ctx,
        {
            "messages": w.messages(prompt),
            "max_tokens": mx,
            "logprobs": True,
            "top_logprobs": 0,
            **extra,
        },
    )


def same(a: w.Gen, b: w.Gen, label: str) -> tuple[list[str], float]:
    """(problems, max logprob difference) of two greedy generations that must be identical."""
    bad = []
    if a.tokens != b.tokens or a.content != b.content or a.reasoning != b.reasoning:
        first = next(
            (
                i
                for i, (x, y) in enumerate(zip(a.tokens, b.tokens, strict=False))
                if x != y
            ),
            min(len(a.tokens), len(b.tokens)),
        )
        bad.append(
            f"{label}: tokens differ at position {first} ({len(a.tokens)} vs {len(b.tokens)} tokens)"
        )
    d = max(
        (abs(x - y) for x, y in zip(a.logprobs, b.logprobs, strict=False)), default=0.0
    )
    return bad, d


def _apc(cell: Cell, ctx: Ctx) -> Outcome:
    c = w.card(ctx)
    claims = bool(((c.get("yunshu") or {}).get("prefix_cache") or {}).get("supported"))
    mx = int(cell.params.get("max_tokens", 24))
    extra = w.thinking_off(c)
    prefix = f"[session {ctx.vars.get('nonce', 'x')}] {LONG_PREFIX}\n"
    q1, q2 = (
        prefix + "Question: which ledger volume is on shelf 12?",
        prefix + "Question: which ledger volume is on shelf 40?",
    )
    bad: list[str] = []
    clearable = clear_all_tiers(ctx)
    cold1 = gen(ctx, q1, mx, extra)
    hit1 = gen(ctx, q1, mx, extra)
    part2 = gen(ctx, q2, mx, extra)
    cold2 = None
    if clearable:
        clear_all_tiers(ctx)
        cold2 = gen(ctx, q2, mx, extra)
    if cold1.cached:
        bad.append(
            f"the first request of a unique prefix reported cached_tokens {cold1.cached}, expected 0"
        )
    restored = cold2.cached if cold2 else 0
    if restored:
        cold2 = None  # the persistent tier gave this request a hit: it is no cold reference (the clear left a tier that still served it)
    gap = "partial_prefix_hit" in ((ctx.model or {}).get("known_gaps") or ())
    gaps: list[
        str
    ] = []  # a declared engine gap is INCONCLUSIVE (never green), not a new FAIL
    for label, g in (("repeat", hit1), ("partial", part2)):
        if claims and g.cached < 1 and gap and label == "partial":
            gaps.append(
                f"partial: no hit (cached_tokens {g.cached}), a known gap of this model"
            )
        elif claims and g.cached < 1:
            bad.append(
                f"{label}: the card claims a prefix cache but cached_tokens is {g.cached} (the cache never hit; cached_tokens cold1 {cold1.cached}, repeat {hit1.cached}, partial {part2.cached})"
            )
        if not claims and g.cached:
            bad.append(
                f"{label}: the card claims no prefix cache but cached_tokens is {g.cached}"
            )
    delta = 0.0
    pairs = [("repeat vs cold", hit1, cold1)] + (
        [("partial vs cold", part2, cold2)] if cold2 else []
    )
    for label, a, b in pairs:
        p, d = same(a, b, label)
        bad += p
        delta = max(delta, d)
    if bad:
        raise Fail("; ".join(bad))
    ev = {
        "claims_prefix_cache": claims,
        "cached_tokens": {"repeat": hit1.cached, "partial": part2.cached},
        "tokens": len(cold1.tokens),
    }
    m = [
        {"name": "max_logprob_delta", "value": delta, "unit": "nat", "kind": "identity"}
    ]
    if gaps:
        return Outcome("INCONCLUSIVE", gaps + ["repeat == cold held"], m, ev)
    if not clearable or restored:
        why = (
            f"the persistent tier restored {restored} tokens after the clear, so the partial hit has no cold reference"
            if restored
            else "POST /v1/yunshu/cache/clear cleared no model (the engine's cache is not behind the route)"
        )
        return Outcome(
            "INCONCLUSIVE",
            [
                f"repeat == cold and the cache engaged, but partial-hit identity is unproven: {why}"
            ],
            m,
            ev,
        )
    return Outcome(evidence=ev, metrics=m)


def media_png(nonce: str, size: int = 224) -> str:
    """A flat PNG as a data: URI whose colour follows the session nonce, so its pixel key is new to every cache tier."""
    import base64
    import hashlib

    from . import binary

    h = hashlib.sha256(nonce.encode()).digest()
    raw = binary.build(
        {"kind": "png", "width": size, "height": size, "rgb": [h[0], h[1], h[2]]}
    )
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def media_mp4(nonce: str) -> str:
    """A short MP4 as a data: URI whose three colours follow the session nonce, so its patch key is new to every cache tier."""
    import base64
    import hashlib

    from . import binary

    h = hashlib.sha256(nonce.encode()).digest()
    cols = [[h[3 * i], h[3 * i + 1], h[3 * i + 2]] for i in range(3)]
    raw = binary.build(
        {
            "kind": "mp4",
            "colours": cols,
            "seconds": 1,
            "fps": 8,
            "width": 256,
            "height": 256,
        }
    )
    return "data:video/mp4;base64," + base64.b64encode(raw).decode()


def _tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Look up the {name} of a ledger volume.",
            "parameters": {
                "type": "object",
                "properties": {"shelf": {"type": "integer"}},
                "required": ["shelf"],
            },
        },
    }


def _apc_isolation(cell: Cell, ctx: Ctx) -> Outcome:
    c = w.card(ctx)
    claims = bool(((c.get("yunshu") or {}).get("prefix_cache") or {}).get("supported"))
    mx = int(cell.params.get("max_tokens", 24))
    extra = w.thinking_off(c)
    system = f"[session {ctx.vars.get('nonce', 'x')}] {LONG_PREFIX}\nAnswer in one short sentence."
    tools = [_tool("owner"), _tool("title"), _tool("year")]
    users = [
        f"Without any tool: which ledger volume is on shelf {n}?" for n in (12, 40, 77)
    ]

    def ask(user: str, tl: list[dict]) -> w.Gen:
        return w.chat(
            ctx,
            {
                "messages": w.messages(user, system),
                "tools": tl,
                "tool_choice": "none",
                "max_tokens": mx,
                "logprobs": True,
                "top_logprobs": 0,
                **extra,
            },
        )

    reordered = list(reversed(tools))
    cases = [(f"user{i}", u, tools) for i, u in enumerate(users)] + [
        ("tool_order", users[0], reordered)
    ]
    clearable = clear_all_tiers(ctx)
    cold: dict[str, w.Gen] = {}
    for name, user, tl in cases:  # each reference starts with every tier empty
        clear_all_tiers(ctx)
        cold[name] = ask(user, tl)
    clear_all_tiers(ctx)
    bad: list[str] = []
    delta = 0.0
    cached: dict[str, int] = {}
    warm_order = [
        ("user0", users[0], tools),
        ("user1", users[1], tools),
        ("user2", users[2], tools),
        ("tool_order", users[0], reordered),
        ("user0", users[0], tools),
    ]
    for i, (name, user, tl) in enumerate(warm_order):
        g = ask(user, tl)
        key = name if i < len(warm_order) - 1 else "user0_again"
        cached[key] = g.cached
        p, d = same(g, cold[name], f"{key} warm vs its own cold")
        bad += p
        delta = max(delta, d)
        if claims and key in ("user1", "user2", "user0_again") and g.cached < 1:
            bad.append(
                f"{key}: the card claims a prefix cache but cached_tokens is {g.cached}"
            )
        if not claims and g.cached:
            bad.append(
                f"{key}: the card claims no prefix cache but cached_tokens is {g.cached}"
            )
    if bad:
        raise Fail("; ".join(bad))
    ev = {
        "claims_prefix_cache": claims,
        "cached_tokens": cached,
        "tokens": len(cold["user0"].tokens),
    }
    m = [
        {"name": "max_logprob_delta", "value": delta, "unit": "nat", "kind": "identity"}
    ]
    if not clearable:
        return Outcome(
            "INCONCLUSIVE",
            [
                "answers equal, but no cache could be cleared, so the cold references may have been warm"
            ],
            m,
            ev,
        )
    return Outcome(evidence=ev, metrics=m)


def _apc_media(cell: Cell, ctx: Ctx) -> Outcome:
    """A media prompt's restored prefix equals a cold prefill (``prefill_stride_rule`` at image prompts: the media prefix ends past the image on
    a piece boundary, and the engine restores it only when that beats recomputing). One image and a long text after it: cold -> exact repeat
    (full hit) -> the same image and text with another question (partial hit) -> every tier cleared -> that question cold again; the repeat and the
    partial hit must equal the cold runs token for token and logprob for logprob, and the server's cached_tokens must show the hits. A model whose
    card claims no prefix cache has nothing to restore: INCONCLUSIVE with that reason, never a vacuous pass. ``media = "video"`` sends a
    generated MP4 as a ``video_url`` part instead of the PNG (a model whose processor takes videos gets pixel_values_videos; the key is the video's
    patches and grid)."""
    c = w.card(ctx)
    claims = bool(((c.get("yunshu") or {}).get("prefix_cache") or {}).get("supported"))
    mx = int(cell.params.get("max_tokens", 24))
    extra = w.thinking_off(c)
    nonce = str(ctx.vars.get("nonce", "x"))
    kind = str(cell.params.get("media", "image"))
    video = {"type": "video_url", "video_url": {"url": media_mp4(nonce)}}
    image = {"type": "image_url", "image_url": {"url": media_png(nonce)}}
    # video_frames: an image next to a video, so the video travels as frame images (the fallback path)
    parts = {"video": [video], "video_frames": [image, video]}.get(kind, [image])
    text = f"[session {nonce}] {LONG_PREFIX}\n"

    def ask(question: str) -> w.Gen:
        content = [*parts, {"type": "text", "text": text + question}]
        return w.chat(
            ctx,
            {
                "messages": [{"role": "user", "content": content}],
                "max_tokens": mx,
                "logprobs": True,
                "top_logprobs": 0,
                **extra,
            },
        )

    qa, qb = (
        "Question: which ledger volume is on shelf 12?",
        "Question: which ledger volume is on shelf 40?",
    )
    clearable = clear_all_tiers(ctx)
    cold1, hit1, part2 = ask(qa), ask(qa), ask(qb)
    cold2 = None
    if clearable:
        clear_all_tiers(ctx)
        cold2 = ask(qb)
    bad: list[str] = []
    if cold1.cached:
        bad.append(
            f"the first request of a unique {kind} reported cached_tokens {cold1.cached}, expected 0"
        )
    restored = cold2.cached if cold2 else 0
    if restored:
        cold2 = None  # a tier still served it: no cold reference
    gap = f"{kind}_prefix_hit" in (
        (getattr(ctx, "model", None) or {}).get("known_gaps") or ()
    )
    gaps: list[
        str
    ] = []  # a declared engine gap is INCONCLUSIVE (never green), not a new FAIL
    if claims:
        for label, g in (("repeat", hit1), ("partial", part2)):
            if g.cached < 1 and gap:
                gaps.append(
                    f"{label}: no hit (cached_tokens {g.cached}), a known gap of this model ({kind}_prefix_hit)"
                )
            elif g.cached < 1:
                bad.append(
                    f"{label}: the card claims a prefix cache but cached_tokens is {g.cached} (the {kind} prefix never hit)"
                )
    delta = 0.0
    pairs = [(f"{kind} repeat vs cold", hit1, cold1)] + (
        [(f"{kind} partial vs cold", part2, cold2)] if cold2 else []
    )
    for label, a, b in pairs:
        p, d = same(a, b, label)
        bad += p
        delta = max(delta, d)
    if bad:
        raise Fail("; ".join(bad))
    ev = {
        "claims_prefix_cache": claims,
        "cached_tokens": {"repeat": hit1.cached, "partial": part2.cached},
        "tokens": len(cold1.tokens),
        "media": kind,
    }
    m = [
        {"name": "max_logprob_delta", "value": delta, "unit": "nat", "kind": "identity"}
    ]
    if gaps:
        return Outcome("INCONCLUSIVE", gaps, m, ev)
    if not claims:
        return Outcome(
            "INCONCLUSIVE",
            [
                f"the card claims no prefix cache for this model: a {kind} prompt restores nothing, so hit == cold is not exercised"
            ],
            m,
            ev,
        )
    if not cold2:
        why = (
            f"the persistent tier restored {restored} tokens after the clear"
            if restored
            else "the cache clear reached no model"
        )
        return Outcome(
            "INCONCLUSIVE",
            [
                f"{kind} repeat == cold and the cache engaged, but the partial hit has no cold reference: {why}"
            ],
            m,
            ev,
        )
    return Outcome(evidence=ev, metrics=m)


def _apc_seeded(cell: Cell, ctx: Ctx) -> Outcome:
    """A seeded SAMPLED request is the same cold and from the prefix cache (VERIFY2 F22: the engine no longer bypasses the cache for a seed, so equality
    rests on keyed sampling being a pure function of (logits, seed, position) and on a hit running the cold prefill's spans). Seed S cold -> seed S again
    (prefix hit, ``cached_tokens > 0`` on a model that claims a cache) -> every tier cleared -> seed S cold: tokens and logprobs equal. Another seed must
    give another text, or sampling was not exercised (INCONCLUSIVE, never a vacuous pass)."""
    c = w.card(ctx)
    claims = bool(((c.get("yunshu") or {}).get("prefix_cache") or {}).get("supported"))
    mx = int(cell.params.get("max_tokens", 24))
    seed = int(cell.params.get("seed", 7))
    extra = {
        **w.thinking_off(c),
        "temperature": float(cell.params.get("temperature", 1.0)),
        "seed": seed,
    }
    prefix = f"[session {ctx.vars.get('nonce', 'x')} seeded] {LONG_PREFIX}\n"
    prompt = prefix + "Question: write one sentence about shelf 12."
    clearable = clear_all_tiers(ctx)
    cold1 = gen(ctx, prompt, mx, extra)
    hit = gen(ctx, prompt, mx, extra)
    others = [
        gen(ctx, prompt, mx, {**extra, "seed": seed + k}) for k in (1, 2, 3)
    ]  # a tiny checkpoint can repeat one token for a seed or two
    prompt_b = prefix + "Question: write one sentence about shelf 40."
    part = gen(
        ctx, prompt_b, mx, extra
    )  # a partial prefix hit: the shared prefix, another question
    cold2 = cold_b = None
    if clearable:
        clear_all_tiers(ctx)
        cold2 = gen(ctx, prompt, mx, extra)
        clear_all_tiers(ctx)
        cold_b = gen(ctx, prompt_b, mx, extra)
    bad: list[str] = []
    if cold1.cached:
        bad.append(
            f"the first request of a unique prefix reported cached_tokens {cold1.cached}, expected 0"
        )
    if claims and hit.cached < 1:
        bad.append(
            f"the card claims a prefix cache but the repeat reported cached_tokens {hit.cached}"
        )
    if claims and part.cached < 1:
        bad.append(
            f"the card claims a prefix cache but the partial-prefix request reported cached_tokens {part.cached}"
        )
    delta = 0.0
    pairs = [("seeded hit vs cold", hit, cold1)] + (
        [("seeded cold after clear vs first cold", cold2, cold1)]
        if cold2 and not cold2.cached
        else []
    )
    if cold_b is not None and not cold_b.cached:
        pairs.append(("seeded partial hit vs cold", part, cold_b))
    for label, a_, b_ in pairs:
        p_, d_ = same(a_, b_, label)
        bad += p_
        delta = max(delta, d_)
    if bad:
        raise Fail("; ".join(bad))
    ev = {
        "claims_prefix_cache": claims,
        "cached_tokens": {"repeat": hit.cached, "partial": part.cached},
        "tokens": len(cold1.tokens),
        "other_seed_differs": any(o.tokens != cold1.tokens for o in others),
    }
    m = [
        {"name": "max_logprob_delta", "value": delta, "unit": "nat", "kind": "identity"}
    ]
    why = []
    if all(o.tokens == cold1.tokens for o in others):
        why.append(
            f"seeds {seed + 1}..{seed + 3} gave the same tokens as seed {seed}: sampling was not exercised"
        )
    if not claims:
        why.append(
            "the card claims no prefix cache: a repeat restores nothing, so hit == cold is not exercised"
        )
    if not cold2 or cold2.cached or not cold_b or cold_b.cached:
        why.append("the clear left no cold reference for the second cold runs")
    return (
        Outcome("INCONCLUSIVE", why, m, ev) if why else Outcome(evidence=ev, metrics=m)
    )


def _apc_split(cell: Cell, ctx: Ctx) -> Outcome:
    """Where does a partial prefix hit stop equalling a cold prefill? For each shared-prefix length: store the prefix (question A), answer
    question B from the partial hit, clear every tier, answer B cold, and compare the two greedy traces. The table says which prefix lengths
    (so which checkpoint counts and remaining-tail sizes) differ and by how much; the cell fails when any row differs."""
    c = w.card(ctx)
    mx = int(cell.params.get("max_tokens", 24))
    extra = w.thinking_off(c)
    rows: list[dict] = []
    for i in range(int(cell.params.get("prior_requests", 0))):
        # earlier traffic on the same server (ab ran smoke and ab_identity, ten 128-token prompts, before apc): state a clear must not keep
        gen(
            ctx,
            f"[session {ctx.vars.get('nonce', 'x')} prior {i}] Explain in three sentences why topic number {i} matters.",
            int(cell.params.get("prior_tokens", 128)),
            extra,
        )
    for n in cell.params.get("prefix_facts", (60, 120, 180, 240)):
        prefix = f"[session {ctx.vars.get('nonce', 'x')} split {n}] {facts(int(n))}\n"
        qa, qb = (
            prefix + "Question: which ledger volume is on shelf 12?",
            prefix + "Question: which ledger volume is on shelf 40?",
        )
        clear_all_tiers(ctx)
        gen(ctx, qa, mx, extra)  # stores the prefix checkpoints
        if cell.params.get("repeat_first", True):
            gen(
                ctx, qa, mx, extra
            )  # the exact repeat apc_hit_equals_cold makes before its partial request (it can leave replay state behind)
        part = gen(ctx, qb, mx, extra)
        clear_all_tiers(ctx)
        cold = gen(ctx, qb, mx, extra)
        if cold.cached:
            rows.append(
                {
                    "prefix_facts": n,
                    "skipped": f"the clear left a tier that restored {cold.cached} tokens",
                }
            )
            continue
        bad, delta = same(part, cold, "partial vs cold")
        rows.append(
            {
                "prefix_facts": n,
                "restored_tokens": part.cached,
                "max_logprob_delta": delta,
                "tokens_equal": not bad,
            }
        )
    run_rows = [
        r for r in rows if "skipped" not in r and r["restored_tokens"]
    ]  # a prefix below the checkpoint grid restores nothing: no partial hit to judge
    if not run_rows:
        return Outcome(
            "INCONCLUSIVE",
            [
                "no prefix length had both a partial hit and a cold reference (below the checkpoint grid, or every clear left a restoring tier)"
            ],
            [],
            {"rows": rows},
        )
    differ = [
        r for r in run_rows if not r["tokens_equal"] or r["max_logprob_delta"] > 0.0
    ]
    if differ:
        raise Fail(
            "partial hit != cold at "
            + "; ".join(f"{r['prefix_facts']} facts (restored {r['restored_tokens']}, logprob delta {r['max_logprob_delta']:.3g}, tokens {'equal' if r['tokens_equal'] else 'differ'})" for r in differ)
            + f" of {len(run_rows)} lengths"
        )  # fmt: skip
    return Outcome(
        evidence={"rows": rows},
        metrics=[
            {
                "name": "max_logprob_delta",
                "value": 0.0,
                "unit": "nat",
                "kind": "identity",
            }
        ],
    )


def _concurrent(cell: Cell, ctx: Ctx) -> Outcome:
    c = w.card(ctx)
    n, mx = int(cell.params.get("n", 4)), int(cell.params.get("max_tokens", 32))
    extra = w.thinking_off(c)
    # sampled rows: temperature > 0 with a per-row seed; a seeded row must give the same tokens solo and inside a batch,
    # and the same row repeated must reproduce itself (a row's stream may not depend on its neighbours or the run)
    temp = cell.params.get("temperature")
    seed_base = int(cell.params.get("seed_base", 1234))
    per_row = [
        {**extra, "temperature": float(temp), "seed": seed_base + i} if temp else extra
        for i in range(n)
    ]
    stagger = float(cell.params.get("stagger_s", 0))
    ramp, span = int(cell.params.get("ramp", 0)), int(cell.params.get("span", 300))
    prompts = [f"[session {ctx.vars.get('nonce', 'x')} request {i}] " + LONG_PREFIX[: 400 + span * i] + f"\nQuestion: what is {i + 3} times {i + 7}?"
               for i in range(n)]  # fmt: skip
    lens = [mx + ramp * i for i in range(n)]
    clear_all_tiers(ctx)
    solo = [gen(ctx, q, m, x) for q, m, x in zip(prompts, lens, per_row, strict=True)]
    clear_all_tiers(ctx)
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=n) as pool:

        def one(i: int) -> w.Gen:
            time.sleep(stagger * i)
            return gen(ctx, prompts[i], lens[i], per_row[i])

        both = list(pool.map(one, range(n)))
    wall = time.monotonic() - t0
    bad, delta = [], 0.0
    degenerate = ""
    degenerate_logprob = -0.05  # a sampled token above probability 0.95 at every step: the distribution is too sharp for a seed to matter
    if temp:
        clear_all_tiers(ctx)
        again = gen(ctx, prompts[0], lens[0], per_row[0])
        p, _ = same(again, solo[0], "seeded row 0 repeated vs first solo")
        bad += p
        other = gen(ctx, prompts[0], lens[0], {**per_row[0], "seed": seed_base + 7919})
        if other.tokens == solo[0].tokens:
            if solo[0].logprobs and min(solo[0].logprobs) > degenerate_logprob:
                # a tiny checkpoint is sharpened (logit gain 40: top-1 probability 0.9997), so no seed can draw another token at a legal
                # temperature (<= 2); the distribution, not the seed, fixed the stream. A real model never gets here.
                degenerate = f"every sampled token had probability above {math.exp(degenerate_logprob):.2f}: another seed cannot draw another token"
            else:
                bad.append(
                    "a different seed sampled the same tokens (the seed does not steer the stream)"
                )
    for i, (a, b) in enumerate(zip(solo, both, strict=True)):
        p, d = same(b, a, f"request {i} concurrent vs solo")
        bad += p
        delta = max(delta, d)
    if bad:
        raise Fail("; ".join(bad))
    if degenerate:
        return Outcome(
            "INCONCLUSIVE",
            [f"solo == concurrent held, but sampling was not exercised ({degenerate})"],
            [],
            {"requests": n, "tokens": [len(g.tokens) for g in solo]},
        )
    return Outcome(
        evidence={"requests": n, "tokens": [len(g.tokens) for g in solo]},
        metrics=[
            {
                "name": "max_logprob_delta",
                "value": delta,
                "unit": "nat",
                "kind": "identity",
            },
            {
                "name": "concurrent_wall_s",
                "value": round(wall, 2),
                "unit": "s",
                "kind": "info",
            },
        ],  # fmt: skip
    )


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    return {
        "apc": _apc,
        "apc_split": _apc_split,
        "apc_media": _apc_media,
        "apc_seeded": _apc_seeded,
        "apc_isolation": _apc_isolation,
        "concurrent": _concurrent,
    }[cell.params["mode"]](cell, ctx)


register("identity", run, validate)
