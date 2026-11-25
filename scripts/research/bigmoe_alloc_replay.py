"""CPU replay: does filling some layers completely (a full arena skips the per-layer host sync) beat spreading the same
total slots over all layers?

  bigmoe_alloc_replay.py TRACE.npz [--fraction 0.65] [--warm 4 8 12 16 20 24] [--out FILE.json]

Per decode token: cost = (layers that still sync) x sync_ms + (experts read) x read_ms. Each session is replayed
seeded-LRU (the engine's policy) with the profile of the sessions from OTHER source files (leave-one-source-out), per-layer
slots either from ``expert_policy.layer_slots`` (traffic concentration, today's engine) or with W layers filled completely
(the most diffuse ones: largest experts-to-cover) and the rest sized by ``layer_slots`` over what remains. The miss counts
are exact for the trace; sync_ms / read_ms are parameters (measured ranges: sync 0.7-2.8 ms per layer call, read 0.35 ms per
missed expert from the page cache, ~3.8 ms from an SSD at 2 GB/s for 7.6 MB). Numpy only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "expert_policy", Path(__file__).resolve().parents[2] / "python" / "yunshu_engine" / "expert_policy.py"
)
expert_policy = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]  # a numpy-only file, loaded by path
sys.modules["expert_policy"] = expert_policy
_spec.loader.exec_module(expert_policy)  # type: ignore[union-attr]


def stem(session: str) -> str:
    """Source file of a session id such as ``agent_agent-8k-0@4096`` -> ``agent-8k-0``."""
    return session.split("@")[0].split("_", 1)[1]


def seeded_lru_misses(steps: np.ndarray, slots: int, order: list[int]) -> tuple[int, int]:
    """(misses, lookups) of an LRU arena of ``slots`` initially holding the first ``slots`` experts of ``order`` (most used
    first); a row's own experts are never evicted by that row."""
    lru: OrderedDict[int, int] = OrderedDict((x, 1) for x in order[:slots][::-1])
    miss = looks = 0
    for row in steps:
        row_set = {int(x) for x in row}
        for x in row_set:
            looks += 1
            miss += x not in lru
        for x in row_set:
            if x in lru:
                lru.move_to_end(x)
            else:
                lru[x] = 1
                while len(lru) > slots:
                    for old in lru:
                        if old not in row_set:
                            del lru[old]
                            break
                    else:
                        lru.popitem(last=False)
    return miss, looks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--fraction", type=float, default=0.65)
    ap.add_argument("--warm", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24])
    ap.add_argument("--sync-ms", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--read-ms", type=float, nargs="+", default=[0.35, 3.8])
    ap.add_argument("--base-ms", type=float, default=28.0, help="resident token time (35.8 tok/s on DS at 1K)")
    ap.add_argument("--out")
    a = ap.parse_args()
    z = np.load(a.trace)
    meta = json.loads(str(z["meta"]))
    layers = sorted(int(x) for x in meta["layers"])
    experts = {ly: int(meta["num_experts"][str(ly)]) for ly in layers}
    floors = {ly: int(meta["top_k"][str(ly)]) for ly in layers}
    sids = sorted({k.split("/")[1] for k in z.files if k.startswith("d/")})
    dec = {s: {ly: z[f"d/{s}/{ly}"] for ly in layers if f"d/{s}/{ly}" in z.files} for s in sids}
    total = int(round(a.fraction * sum(experts.values())))
    uniform = {ly: max(floors[ly], int(round(a.fraction * experts[ly]))) for ly in layers}
    per = {  # per-session, per-layer decode pick counts (summed below over the profile sessions)
        s: {ly: np.bincount(dec[s][ly].reshape(-1), minlength=experts[ly])[: experts[ly]].astype(np.float64) for ly in dec[s]}
        for s in sids
    }
    rows: dict[str, dict] = {}
    arms: list[tuple[str, int | None]] = [("uniform", None), ("cover", 0)] + [(f"warm{w}", w) for w in a.warm]
    for name, w in arms:
        tok = miss_tok = lookups = 0
        syncing = 0.0
        slot_total = 0
        for s in sids:
            prof = {ly: sum((per[t][ly] for t in sids if stem(t) != stem(s)), np.zeros(experts[ly])) for ly in layers}
            slots = uniform if w is None else expert_policy.warm_slots(prof, layers, experts, floors, total, w)
            slot_total = sum(slots.values())
            steps_n = min(v.shape[0] for v in dec[s].values())
            for ly in layers:
                if slots[ly] >= experts[ly]:
                    continue
                mm, nn = seeded_lru_misses(dec[s][ly][:steps_n], slots[ly], expert_policy.seed_order(prof[ly]))
                miss_tok += mm
                lookups += nn
            syncing += sum(1 for ly in layers if slots[ly] < experts[ly]) * steps_n
            tok += steps_n
        nonwarm, mpt = syncing / tok, miss_tok / tok
        rows[name] = dict(
            slots=slot_total,
            hit_rate_streamed_layers=1 - miss_tok / max(lookups, 1),
            misses_per_token=mpt,
            syncing_layers=nonwarm,
            est_tok_s={f"sync{sy}_read{rd}": 1000.0 / (a.base_ms + nonwarm * sy + mpt * rd) for sy in a.sync_ms for rd in a.read_ms},
        )
        r = rows[name]
        print(name, f"slots={r['slots']} hit={r['hit_rate_streamed_layers']:.3f} miss/tok={mpt:.1f} syncing={nonwarm:.1f}",
              {k: round(v, 1) for k, v in r["est_tok_s"].items()}, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(trace=a.trace, fraction=a.fraction, base_ms=a.base_ms, arms=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
