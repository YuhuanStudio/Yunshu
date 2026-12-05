"""How many distinct routed experts a verify forward loads: unique experts over R rows x top-k picks, per layer call.

``install()`` wraps ``tf_flash_next.experts.expert_gateup`` so each call with R > 1 rows reads its PICK back (this serialises the
forward: a counting run, not a timing run) and files the unique-expert count under R. ``report()`` logs, per R, the mean unique
experts, the picks (R x top-k) and their ratio, plus how much of the gate/up/down weight traffic a one-load-per-expert kernel would
save (1 - unique / picks; the shared expert is one more load shared by all R rows). Used through ``spec_round_decomp.py --moe-probe``.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

logger = logging.getLogger("moe_overlap_probe")
EVERY = 4000  # calls between reports


def unique_stats(pick: np.ndarray) -> tuple[int, int]:
    """(distinct experts, picks) of one [R, top_k] pick matrix."""
    flat = np.asarray(pick).reshape(-1)
    return int(np.unique(flat).size), int(flat.size)


def summarize(table: dict[int, list[int]]) -> dict[int, dict[str, float]]:
    """Per row count R: calls, mean unique, mean picks, saved share of routed expert loads."""
    out = {}
    for rows, (calls, uniq, picks) in sorted(table.items()):
        out[rows] = {
            "calls": calls,
            "unique": uniq / calls,
            "picks": picks / calls,
            "saved": 1.0 - uniq / picks,
        }
    return out


def install() -> None:
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts

    table: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    inner = experts.expert_gateup
    count = [0]

    def wrapped(x, logits, top_k, *a, **k):
        out = inner(x, logits, top_k, *a, **k)
        rows = int(x.shape[0])
        if rows > 1:
            pick = out[1]
            mx.eval(pick)
            uniq, picks = unique_stats(np.array(pick))
            row = table[rows]
            row[0] += 1
            row[1] += uniq
            row[2] += picks
            count[0] += 1
            if count[0] % EVERY == 0:
                for r, s in summarize(table).items():
                    logger.warning(
                        "MOE overlap R=%d calls=%d unique=%.2f picks=%.0f saved=%.3f",
                        r,
                        s["calls"],
                        s["unique"],
                        s["picks"],
                        s["saved"],
                    )
        return out

    experts.expert_gateup = wrapped
