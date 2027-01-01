"""Can the next layer's missing experts be predicted early enough to prefetch them? CPU replay of a decode routing trace.

  estream_predict.py TRACE.npz [--fraction 0.5] [--budget 8]

The trace is ``estream_trace_decode.py`` output (``d/<prompt>/<layer>`` int32 [steps, top_k]). For each prompt (decode order)
and layer, the resident set is simulated as an LRU of ``fraction`` of the experts; every miss is an expert read the engine
waits for. A predictor sees only what is known before layer L runs and names up to ``budget`` experts (not resident) to
read ahead during layer L-1's compute; its recall is the share of the real misses it named, its waste the named experts that
were not routed. Predictors: repeat (the experts of the previous token at layer L), repeat2 (previous two tokens), freq
(running most-used experts at layer L), coact (the experts that followed the previous layer's routed experts so far).
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict, defaultdict

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--fraction", type=float, default=0.5)
    ap.add_argument("--budget", type=int, default=8)
    a = ap.parse_args()
    z = np.load(a.trace)
    meta = json.loads(str(z["meta"]))
    layers = sorted(int(x) for x in meta["layers"])
    experts = {int(k): int(v) for k, v in meta["num_experts"].items()}
    prompts = meta["prompts"]
    tot = dict(miss=0, uses=0)
    pred = {
        p: dict(named=0, hit=0, covered=0)
        for p in ("repeat", "repeat2", "freq", "coact")
    }
    for name in prompts:
        arr = {L: z[f"d/{name}/{L}"] for L in layers if f"d/{name}/{L}" in z.files}
        steps = min(v.shape[0] for v in arr.values())
        lru = {L: OrderedDict() for L in layers}
        freq = {L: np.zeros(experts[L]) for L in layers}
        co = {L: defaultdict(lambda: np.zeros(experts[L])) for L in layers}
        for t in range(steps):
            prev_routed = None
            for L in layers:
                now = [int(e) for e in arr[L][t]]
                cap = max(len(now), int(round(a.fraction * experts[L])))
                resident = set(lru[L])
                misses = [e for e in now if e not in resident]
                tot["uses"] += len(now)
                tot["miss"] += len(misses)
                cands = {
                    "repeat": [int(e) for e in arr[L][t - 1]] if t >= 1 else [],
                    "repeat2": (
                        [int(e) for e in arr[L][t - 1]]
                        + [int(e) for e in arr[L][t - 2]]
                    )
                    if t >= 2
                    else [],
                    "freq": list(np.argsort(-freq[L])[: a.budget * 2]),
                    "coact": [],
                }
                if prev_routed is not None and L - 1 in co:
                    score = sum((co[L][e] for e in prev_routed), np.zeros(experts[L]))
                    cands["coact"] = list(np.argsort(-score)[: a.budget * 2])
                for p, c in cands.items():
                    named = [e for e in dict.fromkeys(c) if e not in resident][
                        : a.budget
                    ]
                    pred[p]["named"] += len(named)
                    pred[p]["hit"] += len(set(named) & set(now))
                    pred[p]["covered"] += len(set(named) & set(misses))
                # state updates (what is known after the layer ran)
                if prev_routed is not None:
                    for e0 in prev_routed:
                        co[L][e0][now] += 1
                for e in now:
                    freq[L][e] += 1
                    if e in lru[L]:
                        lru[L].move_to_end(e)
                    else:
                        while len(lru[L]) >= cap:
                            lru[L].popitem(last=False)
                        lru[L][e] = True
                prev_routed = now
    print(
        f"trace {a.trace}: LRU {a.fraction:.0%}: {tot['miss']} misses / {tot['uses']} expert uses (miss rate {tot['miss'] / tot['uses']:.3f}), budget {a.budget} named experts per layer"
    )
    for p, v in pred.items():
        recall = v["covered"] / tot["miss"] if tot["miss"] else 0
        precision = v["hit"] / v["named"] if v["named"] else 0
        waste = (v["named"] - v["hit"]) / max(1, tot["miss"])
        print(
            f"  {p:8s}: recall of misses {recall:.3f}, precision {precision:.3f}, extra reads per real miss {waste:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
