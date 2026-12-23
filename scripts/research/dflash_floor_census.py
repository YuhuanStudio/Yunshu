"""Census for a drafter-sureness floor on the Qwen3.5 DFlash tree planner. Counts only; the planner's trees are unchanged.

For every planned tree it recomputes each node's path probability on the host (a replica of ``search_tree``, checked
against the kernel) and, after the round, which drafted nodes were accepted. Per floor it counts the rounds whose cut
would cross an 8-row verify step and the accepted draft tokens that would have been lost.

The idea is REFUTED, decided before the run, unless some floor crosses a step in at least 20% of the planned trees
while losing under 3% of the accepted draft tokens (over all cells together).

    PYTHONPATH=python gpuq submit --priority -1 --mem-gb 36 -- python scripts/research/dflash_floor_census.py MODEL OUT.json

The extra host reads slow each round, so the node budget (7 or 15, timed) may settle differently from a served run.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path

FLOORS = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5)
ROWS_PER_STEP = 8
MIN_CROSSING = 0.20
MAX_LOST = 0.03
BINS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.01)


def search_paths(cands, unary, hproj, succ, pred, anchor, nodes):
    """``search_tree`` on host arrays (numpy float32: ``cands``/``unary`` [D, K], ``hproj`` [D, R], ``succ``/``pred``
    [D, K, R], ``anchor`` [R]): ``(tokens, parents, probability of each node's path)`` in best-first order."""
    import numpy as np

    d_max = cands.shape[0]
    tokens, parents, probs = [], [], []
    heap: list[tuple] = []  # (cumulative log p, parent node, depth, candidate)
    depth, parent, previous, cumulative = 0, 0, None, np.float32(0.0)
    for node in range(nodes):
        if depth < d_max:
            left = anchor if previous is None else pred[previous]
            dot = (left[None, :] * hproj[depth][None, :] * succ[depth]).sum(-1)
            scores = (unary[depth] + np.float32(0.6) * dot) / np.float32(1.5)
            top = scores.max()
            norm = top + np.log(np.exp(scores - top).sum())
            scores = scores.copy()
            for _ in range(4):
                best = int(np.argmax(scores))
                step = min(scores[best] - norm, np.float32(-0.0001))
                heap.append((cumulative + step, parent, depth, best))
                scores[best] = -np.inf
        pick = max(range(len(heap)), key=lambda j: (heap[j][0], -j))
        cumulative, up, at, cand = heap[pick]
        tokens.append(int(cands[at, cand]))
        parents.append(up)
        probs.append(float(math.exp(cumulative)))
        previous, depth, parent = (at, cand), at + 1, node + 1
        heap[pick] = heap[-1]
        heap.pop()
    return tokens, parents, probs


def accepted_ranks(tokens, parents, accepted) -> list[int]:
    """The planned nodes (0-based, best-first rank) that the accepted draft tokens walked, root first."""
    at, ranks = 0, []
    for token in accepted:
        child = next(
            (
                i
                for i, (t, p) in enumerate(zip(tokens, parents, strict=True))
                if p == at and t == token
            ),
            None,
        )
        if child is None:
            break
        ranks.append(child)
        at = child + 1
    return ranks


def cut(probs, floor: float) -> int:
    """Nodes a floor keeps: the best-first prefix whose path probability stays at or above it, at least one."""
    kept = 0
    for p in probs:
        if p < floor:
            break
        kept += 1
    return max(1, kept)


def summarise(rounds: list[dict]) -> dict:
    """``rounds``: ``{"probs": [...], "ranks": [...]}`` per planned tree."""
    accepted = sum(len(r["ranks"]) for r in rounds)
    floors = {}
    for floor in FLOORS:
        crossing = lost = saved = 0
        for r in rounds:
            planned, kept = len(r["probs"]), cut(r["probs"], floor)
            steps = math.ceil((1 + planned) / ROWS_PER_STEP)
            crossing += math.ceil((1 + kept) / ROWS_PER_STEP) < steps
            saved += planned - kept
            first = next(
                (i for i, rank in enumerate(r["ranks"]) if rank >= kept),
                len(r["ranks"]),
            )
            lost += len(r["ranks"]) - first
        floors[str(floor)] = {
            "crossing_share": crossing / len(rounds) if rounds else 0.0,
            "lost_share": lost / accepted if accepted else 0.0,
            "rows_saved_per_round": saved / len(rounds) if rounds else 0.0,
        }

    def histogram(values):
        return [
            sum(lo <= v < hi for v in values)
            for lo, hi in zip(BINS, BINS[1:], strict=False)
        ]

    alive = [
        k
        for k, v in floors.items()
        if v["crossing_share"] >= MIN_CROSSING and v["lost_share"] < MAX_LOST
    ]
    return {
        "planned_trees": len(rounds),
        "accepted_draft_tokens": accepted,
        "floors": floors,
        "bins": list(BINS),
        "last_node_probability": histogram([r["probs"][-1] for r in rounds]),
        "probability_at_the_step": histogram(
            [
                r["probs"][ROWS_PER_STEP - 2]
                for r in rounds
                if len(r["probs"]) >= ROWS_PER_STEP
            ]
        ),
        "floors_alive": alive,
        "verdict": "open" if alive else "refuted",
    }


def install(rounds: list[dict]):
    """Wrap the planner and the emit call of the Qwen3.5 DFlash batch to record; both return the originals' values."""
    import mlx.core as mx
    import numpy as np

    from yunshu_engine.arch.qwen35 import dflash, dflash_plan

    plan, forward, emit = dflash.plan_window_tree, dflash.forward, dflash.emit_path
    # a planned tree is followed by its shape object into the round's window, and by the window's cache to the row
    planned: dict[int, dict] = {}
    in_flight: dict[int, dict] = {}
    checked = [0]

    def host(a):
        return np.array(a.astype(mx.float32))

    def recorded_plan(lat, nodes, depth):
        out = plan(lat, nodes, depth)
        tokens, parents, probs = search_paths(
            np.array(lat.cands),
            host(lat.unary),
            host(lat.hproj),
            host(lat.succ),
            host(lat.pred),
            host(lat.anchor).reshape(-1),
            nodes,
        )
        if checked[0] < 50:
            want_t, want_p = dflash_plan.search_tree(lat, nodes)
            if want_t.tolist() != tokens or want_p.tolist()[1:] != parents:
                raise SystemExit("census: the host replica differs from search_tree")
            checked[0] += 1
        planned[id(out[3])] = {"tokens": tokens, "parents": parents, "probs": probs}
        return out

    def recorded_forward(lm, windows, *a, **kw):
        for w in windows:
            rec = planned.pop(id(w.shape), None)
            if rec is not None:
                in_flight[id(w.cache)] = rec
        return forward(lm, windows, *a, **kw)

    def recorded_emit(driver, r, path, committed, *a, **kw):
        rec = in_flight.pop(id(r.cache), None)
        if rec is not None:
            drafts = [int(x) for x in committed[: len(path) - 1]]
            rounds.append(
                {
                    "probs": rec["probs"],
                    "ranks": accepted_ranks(rec["tokens"], rec["parents"], drafts),
                }
            )
        return emit(driver, r, path, committed, *a, **kw)

    dflash.plan_window_tree = recorded_plan
    dflash.forward = recorded_forward
    dflash.emit_path = recorded_emit


async def run(model: str, out: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).parent))
    from omlx_gap_bench import CODE, MATH, PROSE

    from yunshu_engine.engine import Engine

    rounds: list[dict] = []
    install(rounds)
    engine = Engine(model)
    await engine.start()
    cells: dict = {}

    async def one(prompt: str, tokens: int):
        return await engine.generate(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=tokens,
            temperature=0.0,
            enable_thinking=False,
        )

    long_prompt = (PROSE + "\n" + CODE + "\n") * 60 + "Summarise the above."
    try:
        for name, prompts, tokens in (
            ("prose1k", [PROSE], 1024),
            ("code1k", [CODE], 1024),
            ("math1k", [MATH], 1024),
            ("ctx8k", [long_prompt], 512),
            ("c4", [PROSE, CODE, MATH, PROSE], 512),
        ):
            start = len(rounds)
            got = await asyncio.gather(*(one(p, tokens) for p in prompts))
            mine = rounds[start:]
            cells[name] = {
                "prompt_tokens": [g.get("prompt_tokens") for g in got],
                **(summarise(mine) if mine else {"planned_trees": 0}),
            }
            out.write_text(json.dumps({"cells": cells}))
            print(name, json.dumps(cells[name]), flush=True)
            if not mine:
                raise SystemExit(f"census: no tree was planned in {name} (no DFlash?)")
    finally:
        await engine.stop()
    result = {"cells": cells, "all": summarise(rounds)}
    out.write_text(json.dumps(result))
    print("ALL", json.dumps(result["all"]), flush=True)
    return result


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1], Path(sys.argv[2])))
