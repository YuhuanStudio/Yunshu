"""CPU replay of bigmoe_trace.py output: expert residency policies, pruning generalisation, prefill union.

  bigmoe_replay.py TRACE.npz [--fractions 0.25 0.5 0.75 0.9] [--out FILE.json]

Per layer, a decode step looks up the distinct experts of its top-k row; a hit is an expert resident at the start
of the step. Each session is replayed cold, one layer at a time; the held-out profile of a session is the decode
(and prefill) pick counts of the sessions of the OTHER kinds (leave-one-kind-out), a hard generalisation test.
Policies: lru, static (pin the profile's top slots, never change), static+lru (half pinned, half LRU),
slru (25 percent probationary / 75 percent protected), oracle (pin the session's own top slots, an upper bound),
seed+lru (LRU arena initially holding the profile's top slots). Pruning: share of decode picks that fall in the
profile's top-q experts per layer (q = 0.75, 0.875), a lossy option's coverage. Prefill: distinct experts per
layer per 512-token chunk (the read volume of a streamed prefill).
"""

from __future__ import annotations

import argparse
import collections
import json
from collections import OrderedDict

import numpy as np


def load(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    dec, pre = {}, {}
    for key in z.files:
        if key == "meta":
            continue
        ph, sid, layer = key.split("/")[0], key.split("/")[1], int(key.split("/")[2])
        (dec if ph == "d" else pre).setdefault(sid, {})[layer] = z[key]
    return meta, dec, pre


def counts(sessions, traces, layer, e):
    c = np.zeros(e, np.int64)
    for s in sessions:
        a = traces.get(s, {}).get(layer)
        if a is not None:
            np.add.at(c, a.ravel(), 1)
    return c


def replay_layer(steps, e, slots, policy, seed=None, pin=None):
    """Returns (hits, lookups). steps: [S, k]."""
    hits = looks = 0
    if policy in ("static", "oracle"):
        pinned = set(pin[:slots].tolist())
        for row in steps:
            for x in set(row.tolist()):
                looks += 1
                hits += x in pinned
        return hits, looks
    if policy == "static+lru":
        npin = slots // 2
        pinned = set(pin[:npin].tolist())
        lru, cap = OrderedDict(), slots - npin
    elif policy == "slru":
        prob_cap = max(1, slots // 4)
        prob, prot = OrderedDict(), OrderedDict()
        prot_cap = slots - prob_cap
        for row in steps:
            row_set = set(row.tolist())
            for x in row_set:
                looks += 1
                hits += x in prob or x in prot
            for x in row_set:
                if x in prot:
                    prot.move_to_end(x)
                elif x in prob:
                    del prob[x]
                    prot[x] = 1
                    while len(prot) > prot_cap:
                        old, _ = prot.popitem(last=False)
                        prob[old] = 1
                else:
                    prob[x] = 1
                while len(prob) > prob_cap:
                    prob.popitem(last=False)
        return hits, looks
    else:
        lru, cap, pinned = OrderedDict(), slots, set()
        if policy == "seed+lru" and pin is not None:
            for x in pin[:slots][::-1].tolist():
                lru[x] = 1
    for row in steps:
        row_set = set(row.tolist())
        for x in row_set:
            looks += 1
            hits += x in pinned or x in lru
        for x in row_set:
            if x in pinned:
                continue
            if x in lru:
                lru.move_to_end(x)
            else:
                lru[x] = 1
                while len(lru) > cap:
                    for old in lru:
                        if old not in row_set:
                            del lru[old]
                            break
                    else:
                        lru.popitem(last=False)
    return hits, looks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument(
        "--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 0.9]
    )
    ap.add_argument("--out")
    a = ap.parse_args()
    meta, dec, pre = load(a.trace)
    layers = meta["layers"]
    kind = {s: m["kind"] for s, m in meta["sessions"].items()}
    sids = sorted(dec)
    res = dict(
        model=meta["model"],
        sessions=len(sids),
        kinds=dict(collections.Counter(kind[s] for s in sids)),
        policies={},
        pruning={},
        prefill={},
    )
    pols = ("lru", "static", "static+lru", "slru", "seed+lru", "oracle")
    for f in a.fractions:
        tot = {p: [0, 0] for p in pols}
        bykind = {p: collections.defaultdict(lambda: [0, 0]) for p in pols}
        for s in sids:
            others = [t for t in sids if kind[t] != kind[s]]
            for ly in layers:
                steps = dec[s].get(ly)
                if steps is None:
                    continue
                e = meta["num_experts"][str(ly)]
                slots = max(int(round(f * e)), meta["top_k"][str(ly)])
                prof = np.argsort(-counts(others, dec, ly, e), kind="stable")
                own = np.argsort(-counts([s], dec, ly, e), kind="stable")
                for p in pols:
                    h, n = replay_layer(
                        steps, e, slots, p, pin=own if p == "oracle" else prof
                    )
                    tot[p][0] += h
                    tot[p][1] += n
                    bykind[p][kind[s]][0] += h
                    bykind[p][kind[s]][1] += n
        res["policies"][str(f)] = {
            p: dict(
                hit=tot[p][0] / max(tot[p][1], 1),
                by_kind={k: v[0] / max(v[1], 1) for k, v in bykind[p].items()},
            )
            for p in pols
        }
    for q in (0.75, 0.875):
        hit = n = 0
        bk = collections.defaultdict(lambda: [0, 0])
        for s in sids:
            others = [t for t in sids if kind[t] != kind[s]]
            for ly in layers:
                steps = dec[s].get(ly)
                if steps is None:
                    continue
                e = meta["num_experts"][str(ly)]
                keep = set(
                    np.argsort(-counts(others, dec, ly, e), kind="stable")[
                        : int(q * e)
                    ].tolist()
                )
                m = np.isin(steps, list(keep))
                hit += int(m.sum())
                n += m.size
                bk[kind[s]][0] += int(m.sum())
                bk[kind[s]][1] += m.size
        res["pruning"][str(q)] = dict(
            pick_coverage=hit / n, by_kind={k: v[0] / v[1] for k, v in bk.items()}
        )
    ud = []
    for s in sids:
        for ly in layers:
            a_ = pre.get(s, {}).get(ly)
            if a_ is None:
                continue
            e = meta["num_experts"][str(ly)]
            for i in range(0, len(a_), 512):
                ud.append(len(np.unique(a_[i : i + 512])) / e)
    if ud:
        res["prefill"] = dict(
            distinct_share_per_512_chunk_mean=float(np.mean(ud)),
            p10=float(np.percentile(ud, 10)),
        )
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
