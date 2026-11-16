"""CPU replay of recorded decode routing (estream_trace_decode.py output): expert-arena policies vs resident fraction.

  estream_replay.py TRACE.npz [--fractions 0.25 0.5 0.75]

Each prompt is replayed on its own from a cold arena, one layer at a time. A decode step is one call per layer; its
lookups are the distinct experts of that step's top-k row (as LayerArena.ensure counts them). Policies:

  lru           uniform slots per layer; evict the least recently used resident not routed this step (LayerArena today).
  heat          uniform slots, cold start. heat[e] += 1 per routed pick (counted before the step's decisions); heat *= 0.9
                every 256 decode tokens. A miss fills a free slot; otherwise it replaces the coldest resident (not routed
                this step, lowest id on ties) only if heat[miss] > heat[coldest] * 1.25 + 1; else it is read, not cached.
  heat+profile  heat, with the slots initially holding the experts with the most decode picks in the OTHER prompts
                (leave one prompt out; the held-out prompt is the one replayed).
  alloc         heat+profile with slots per layer proportional to the experts needed to cover 90 percent of that layer's
                profile traffic. Same total budget as uniform; floor top_k, cap num_experts (water-filling, integers by
                largest remainder, so the result is deterministic).

Metrics: decode hit rate = hits / (hits + misses) over distinct-expert lookups; miss records per token = expert reads
per decode token summed over layers (one record = one expert; bytes are not modelled here).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

DECAY, DECAY_EVERY, BAR, PLUS, COVER = 0.9, 256, 1.25, 1.0, 0.9
POLICIES = ("lru", "heat", "heat+profile", "alloc")


def load_trace(path: str):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    traces: dict[tuple[str, int], np.ndarray] = {}
    for k in z.files:
        if k.startswith("d/"):
            _, p, layer = k.split("/", 2)
            traces[(p, int(layer))] = z[k].astype(np.int64)
    prompts = [p for p in meta.get("prompts", []) if any(q == p for q, _ in traces)] or sorted({p for p, _ in traces})
    layers = sorted({layer for _, layer in traces})
    num_experts = {int(k): int(v) for k, v in meta.get("num_experts", {}).items()}
    E = {l: max(num_experts.get(l, 0), int(max(traces[(p, l)].max() for p in prompts if (p, l) in traces)) + 1) for l in layers}
    K = {l: max(traces[(p, l)].shape[1] for p in prompts if (p, l) in traces) for l in layers}
    return meta, traces, prompts, layers, E, K


def synthetic_trace(layers: int = 6, experts: int = 128, top_k: int = 8, steps: int = 600):
    """A deterministic Zipf routing trace for four prompts: a per-layer popularity shared by all prompts plus a
    prompt-specific tilt, so a profile from the other prompts helps without being perfect. For testing the harness."""
    rng = np.random.RandomState(7)
    prompts = ["code", "prose", "zh", "tools"]
    traces = {}
    for layer in range(layers):
        base = 1.0 / np.arange(1, experts + 1) ** (0.6 + 0.1 * layer)
        base = base[rng.permutation(experts)]
        for p in prompts:
            w = base * np.exp(rng.normal(0, 0.5, experts))
            w /= w.sum()
            traces[(p, layer)] = np.stack([rng.choice(experts, top_k, replace=False, p=w) for _ in range(steps)]).astype(np.int64)
    ls = list(range(layers))
    return {"model": "synthetic"}, traces, prompts, ls, {l: experts for l in ls}, {l: top_k for l in ls}


def simulate(rows: np.ndarray, E: int, slots: int, policy: str, init=()) -> tuple[int, int]:
    """One layer, one prompt. ``rows`` [steps, K]. Returns (hits, misses) over distinct-expert lookups."""
    res: dict[int, int] = {}  # resident expert -> last use step (lru ordering)
    heat = np.zeros(E)
    hits = misses = 0
    for e in list(init)[:slots]:
        res[int(e)] = -1
    for t, row in enumerate(rows):
        routed = sorted(set(int(x) for x in row))
        pinned = set(routed)
        if policy != "lru":
            np.add.at(heat, row, 1.0)
        for e in routed:
            if e in res:
                hits += 1
                res[e] = t
                continue
            misses += 1
            if len(res) < slots:
                res[e] = t
                continue
            cand = [x for x in res if x not in pinned]
            if not cand:
                continue  # every resident is needed this step: read, not cached
            if policy == "lru":
                victim = min(cand, key=lambda x: (res[x], x))
                del res[victim]
                res[e] = t
            else:
                coldest = min(cand, key=lambda x: (heat[x], x))
                if heat[e] > heat[coldest] * BAR + PLUS:
                    del res[coldest]
                    res[e] = t
        if policy != "lru" and (t + 1) % DECAY_EVERY == 0:
            heat *= DECAY
    return hits, misses


def profile_counts(traces, prompts, p: str, layer: int, E: int) -> np.ndarray:
    counts = np.zeros(E, dtype=np.int64)
    for q in prompts:
        if q != p and (q, layer) in traces:
            counts += np.bincount(traces[(q, layer)].reshape(-1), minlength=E)[:E]
    return counts


def cover_k(counts: np.ndarray, lo: int, hi: int) -> int:
    """Experts needed to cover COVER of the traffic, clipped to [lo, hi]."""
    total = int(counts.sum())
    if total == 0:
        return lo
    cum = np.cumsum(np.sort(counts)[::-1])
    k = int(np.searchsorted(cum, COVER * total)) + 1
    return min(max(k, lo), hi)


def allocate(total: int, weights: list[int], lo: list[int], hi: list[int]) -> list[int]:
    """Integer slots per layer summing to ``total``, proportional to ``weights``, within [lo, hi]."""
    n = len(weights)
    lo = [min(a, b) for a, b in zip(lo, hi)]
    total = min(max(total, sum(lo)), sum(hi))
    fixed: dict[int, float] = {}
    while True:
        free = [i for i in range(n) if i not in fixed]
        if not free:
            break
        rem = total - sum(fixed.values())
        wsum = sum(weights[i] for i in free)
        raw = {i: rem * weights[i] / wsum for i in free}
        over = [i for i in free if raw[i] > hi[i]]
        under = [i for i in free if raw[i] < lo[i]]
        if not over and not under:
            break
        for i in over:
            fixed[i] = hi[i]
        for i in under:
            fixed[i] = lo[i]
    out = [0] * n
    for i, v in fixed.items():
        out[i] = int(v)
    free = [i for i in range(n) if i not in fixed]
    if free:
        rem = total - sum(fixed.values())
        wsum = sum(weights[i] for i in free)
        raw = {i: rem * weights[i] / wsum for i in free}
        for i in free:
            out[i] = int(np.floor(raw[i]))
        left = int(round(rem - sum(out[i] for i in free)))
        for i in sorted(free, key=lambda i: (-(raw[i] - np.floor(raw[i])), i))[:left]:
            out[i] += 1
    return out


def replay(traces, prompts, layers, E, K, f: float, policy: str) -> dict:
    uniform = {l: max(1, round(f * E[l])) for l in layers}
    budget = sum(uniform.values())
    hits = misses = tokens = 0
    per_prompt = {}
    for p in prompts:
        if not any((p, l) in traces for l in layers):
            continue
        slots = dict(uniform)
        init = {l: [] for l in layers}
        if policy in ("heat+profile", "alloc"):
            counts = {l: profile_counts(traces, prompts, p, l, E[l]) for l in layers}
            if policy == "alloc":
                lo = [min(K[l], E[l]) for l in layers]
                hi = [E[l] for l in layers]
                ks = [cover_k(counts[l], lo[i], hi[i]) for i, l in enumerate(layers)]
                slots = dict(zip(layers, allocate(budget, [max(1, k) for k in ks], lo, hi)))
            init = {l: [int(e) for e in np.argsort(-counts[l], kind="stable") if counts[l][e] > 0] for l in layers}
        ph = pm = 0
        steps = 0
        for l in layers:
            if (p, l) not in traces:
                continue
            rows = traces[(p, l)]
            steps = max(steps, len(rows))
            h, m = simulate(rows, E[l], slots[l], "lru" if policy == "lru" else "heat", init[l])
            ph += h
            pm += m
        hits += ph
        misses += pm
        tokens += steps
        per_prompt[p] = (ph, pm, steps)
    return dict(hits=hits, misses=misses, tokens=tokens, per_prompt=per_prompt, budget=budget)


def fmt_rate(h: int, m: int) -> str:
    return f"{h / (h + m):.4f}" if h + m else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--synthetic", action="store_true", help="replay a built-in Zipf trace (harness test)")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    a = ap.parse_args()
    meta, traces, prompts, layers, E, K = synthetic_trace() if a.synthetic else load_trace(a.trace)
    print(f"{meta.get('model', '?')}: {len(layers)} layers, prompts {prompts}, E {min(E.values())}..{max(E.values())}, "
          f"top_k {min(K.values())}..{max(K.values())}")
    for p in prompts:
        steps = [len(traces[(p, l)]) for l in layers if (p, l) in traces]
        print(f"  {p}: decode steps {min(steps)}..{max(steps)} per layer")
    profile_ok = len(prompts) >= 2
    if not profile_ok:
        print("  single prompt: profile policies need at least two prompts; skipped")
    for f in a.fractions:
        print(f"\nresident fraction {f:.2f}")
        print(f"  {'policy':<14}{'hit_rate':>10}{'miss_rec/tok':>14}   per-prompt hit rate")
        for policy in a.policies:
            if policy in ("heat+profile", "alloc") and not profile_ok:
                continue
            r = replay(traces, prompts, layers, E, K, f, policy)
            per = " ".join(f"{p}={fmt_rate(h, m)}" for p, (h, m, _) in r["per_prompt"].items())
            mpt = r["misses"] / max(1, r["tokens"])
            print(f"  {policy:<14}{fmt_rate(r['hits'], r['misses']):>10}{mpt:>14.2f}   {per}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
