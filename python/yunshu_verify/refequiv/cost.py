"""M25: a deterministic cost model of one captured round, from the Metal dispatch trace and the bytes each dispatch binds.

``metalrt_cap_dump`` gives name, grid and threadgroup size per dispatch; ``metalrt_cap_dump_bytes`` the bound buffer range sizes and the
setBytes constants. The model prices a round as ``sum(max(bytes_i / BW, FLOOR_US))``: decode is memory-bound, and the bound range is an
upper bound of what a kernel touches (an allocated KV buffer counts whole), which is identical in base and cand, so the model is used for
the DELTA between two trees, never as an absolute time. FLOPs are not modeled (a kernel's arithmetic is not in its launch record); a
changed kernel NAME is therefore never priced: it always needs wall-clock pairs. Pure (no MLX), unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

BW_GBPS = 540.0  # sustained device bandwidth of an M5 Max class machine (the roofline slope; only ratios of rounds are used)
FLOOR_US = 3.0  # a dispatch is never faster than its launch / tail
MOVES_PCT = 1.0  # a predicted change of the round at or over this moves the decision to wall-clock pairs


@dataclass(frozen=True)
class Line:
    bound: int  # distinct bound buffer bytes (range after the offset)
    consts: int  # setBytes bytes
    n_bufs: int
    ids: tuple[tuple[int, int], ...]  # (allocation id, bytes)


def parse_bytes(text: str) -> list[Line]:
    """Parse a ``metalrt_cap_dump_bytes`` text; a malformed line raises ValueError (fail closed)."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        f = line.split("\t")
        if len(f) != 4:
            raise ValueError(f"bytes line {n}: {len(f)} fields, want 4: {line[:80]!r}")
        ids = tuple(
            (int(a), int(b)) for a, b in (p.split(":") for p in f[3].split(",") if p)
        )
        out.append(Line(int(f[0]), int(f[1]), int(f[2]), ids))
    return out


def round_cost(
    names: list[str],
    lines: list[Line],
    bw_gbps: float = BW_GBPS,
    floor_us: float = FLOOR_US,
) -> dict:
    """{dispatches, bytes, bytes_unique, predicted_us, by_kernel}: bytes are summed per dispatch (traffic), ``bytes_unique`` counts each
    allocation once (the working set); ``by_kernel`` lists the 8 kernels with the most predicted time."""
    if len(names) != len(lines):
        raise ValueError(
            f"{len(names)} dispatches but {len(lines)} byte lines: the two dumps are not of the same capture"
        )
    per: dict[str, float] = {}
    total_us = 0.0
    seen: dict[int, int] = {}
    for nm, ln in zip(names, lines, strict=True):
        us = max(
            ln.bound / (bw_gbps * 1e3), floor_us
        )  # bytes / (GB/s * 1e3) = microseconds
        per[nm] = per.get(nm, 0.0) + us
        total_us += us
        for i, sz in ln.ids:
            seen[i] = max(seen.get(i, 0), sz)
    top = sorted(per.items(), key=lambda kv: -kv[1])[:8]
    return {
        "dispatches": len(lines),
        "bytes": sum(ln.bound for ln in lines),
        "bytes_unique": sum(seen.values()),
        "predicted_us": round(total_us, 1),
        "by_kernel": {k: round(v, 1) for k, v in top},
    }


def compare_costs(base: dict, cand: dict, names_changed: bool) -> dict:
    """The predicted change of a round and whether it moves the decision to wall-clock pairs. A changed kernel name is never priced."""
    b, c = base["predicted_us"], cand["predicted_us"]
    delta = (c / b - 1.0) * 100.0 if b > 0 else 0.0
    moves = names_changed or abs(delta) >= MOVES_PCT
    if names_changed:
        why = "a kernel was added, removed or replaced: its arithmetic is not modeled"
    elif moves:
        why = f"predicted round time moves {delta:+.2f} % (>= {MOVES_PCT:g} %)"
    else:
        why = f"predicted round time moves {delta:+.2f} % (< {MOVES_PCT:g} %)"
    return {
        "base_us": b,
        "cand_us": c,
        "delta_pct": round(delta, 3),
        "bytes_delta": cand["bytes"] - base["bytes"],
        "wall_pairs": moves,
        "why": why,
    }
