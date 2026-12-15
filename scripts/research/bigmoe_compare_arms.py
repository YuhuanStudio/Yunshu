"""Summarise bigmoe_serve_probe.py results and check reply identity across arms and against an earlier run.

  bigmoe_compare_arms.py NEW.json [--ref OLD.json] [--ref-arm streamed65]

Per arm: decode tok/s (mean over the requests of each kind), TTFT of the cold prefills, hit rate and per-decode-layer-call
milliseconds (sync / post / gap) from the server's own counters. Identity: every request is keyed by (mode family, rung or
session, repeat index); its reply hash must equal (a) the plain / spec twin in the same arm and (b) the same request in
every other arm and in the reference run. Exit 1 on any difference or any request error (a missing result is not a pass).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict


def keyed(requests):
    seen: dict[tuple, int] = defaultdict(int)
    out = {}
    for q in requests:
        mode = q.get("mode", "")
        family = (
            "ladder"
            if mode.startswith("ladder")
            else "cold"
            if mode == "cold_prefill"
            else "session"
        )
        where = q.get("rung") if family != "session" else q.get("session")
        base = (family, where)
        kind = "spec" if mode.endswith("spec") else "plain"
        n = seen[(base, kind)]
        seen[(base, kind)] += 1
        out[(*base, kind, n)] = q
    return out


def mean(xs):
    xs = [x for x in xs if x]
    return sum(xs) / len(xs) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("--ref")
    ap.add_argument("--ref-arm", default="streamed65")
    a = ap.parse_args()
    new = json.load(open(a.new))
    bad = 0
    table = {}
    hashes: dict[tuple, dict[str, str]] = defaultdict(dict)
    for arm, r in new["arms"].items():
        if r.get("error"):
            print(f"{arm}: ERROR {r['error']}")
            bad += 1
            continue
        k = keyed(r["requests"])
        errs = [q for q in r["requests"] if q.get("error")]
        bad += len(errs)
        row = {}
        for kind in ("plain", "spec"):
            for fam in ("ladder", "session"):
                row[f"{fam}_{kind}_tok_s"] = mean(
                    [
                        q.get("decode_tok_s")
                        for key, q in k.items()
                        if key[0] == fam and key[2] == kind
                    ]
                )
        row["cold_ttft_s"] = {
            str(key[1]): round(q["ttft_s"], 1)
            for key, q in k.items()
            if key[0] == "cold" and q.get("ttft_s")
        }
        dec = [
            q["estream"]
            for q in r["requests"]
            if q.get("estream") and q.get("mode", "").endswith(("plain", "spec"))
        ]
        hits = sum(d["hits"] for d in dec)
        miss = sum(d["misses"] for d in dec)
        row["decode_hit_rate"] = hits / (hits + miss) if hits + miss else None
        row["misses_per_request"] = miss / len(dec) if dec else None
        pc = [d["per_decode_call_ms"] for d in dec if d.get("per_decode_call_ms")]
        row["per_decode_call_ms"] = (
            {
                k2: round(mean([p[k2] for p in pc]) or 0, 3)
                for k2 in ("dec_sync", "dec_post", "dec_gap")
            }
            if pc
            else None
        )
        row["attach"] = r.get("attach")
        row["peak"] = r.get("peak")
        table[arm] = row
        for key, q in k.items():
            if q.get("text_sha"):
                hashes[key][arm] = q["text_sha"]
        for key, q in k.items():  # plain == spec twin
            if key[2] == "spec" and (*key[:2], "plain", key[3]) in k:
                if q.get("text_sha") != k[(*key[:2], "plain", key[3])].get("text_sha"):
                    print(f"{arm}: spec != plain at {key}")
                    bad += 1
    if a.ref:
        ref = json.load(open(a.ref))["arms"].get(a.ref_arm, {})
        for key, q in keyed(ref.get("requests", [])).items():
            if q.get("text_sha"):
                hashes[key]["ref"] = q["text_sha"]
    for key, by_arm in sorted(hashes.items(), key=str):
        if len(set(by_arm.values())) > 1:
            print(f"hash differs at {key}: {by_arm}")
            bad += 1
    print(json.dumps(table, indent=1, default=str))
    print(
        "identity:",
        "FAIL"
        if bad
        else f"all reply hashes equal across {len(table)} arms"
        + (" and the reference" if a.ref else ""),
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
