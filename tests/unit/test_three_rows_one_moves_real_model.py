"""Three Qwen4 rows decode side by side; one moves to the other round driver and back while the others go on, on a real checkpoint.

1. Around every hand-over everything each of the three rows owns (K/V, index keys and positions, recurrent and convolution
   state, the head's cache, every number beside them) is hashed: nothing may change, neither of the row that moves nor of the
   others. One extra run alters an array of a row that does not move, to show that the comparison sees it.
2. Rows side by side are not promised the bits of a row alone. Where a reply leaves the one alone, the two tokens must be
   nearly level: read afresh, the token taken is at most ``LEVEL`` below the best.
3. Every reply is read afresh with its own tokens. Regret is how far a token is below the best one there. No reply beside a move
   has a mean regret above twice the worst of the replies without one (+0.002), nor a token above their worst + 0.5.

The tiny Qwen4 by default; ``M3_MODELS`` may name a directory with another one in its place."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.fixed_host import fixed_host
from tests.support.row_state import differences, everything
from yunshu_engine import batch_runner as br
from yunshu_engine.round_driver.driver import RoundDriver
from yunshu_engine.serving.work_scheduler import WorkClass
from yunshu_verify import paths

N = 300
LEVEL = 0.5
STORY = "The lighthouse keeper {} had found a map in the cellar. This is the long story of what happened next, with many names and places.\n\nChapter 1\n\n"
NAMES = ("Anna", "Bruno", "Clara")
moves: list[dict] = []
spoil = [False]
real = RoundDriver.hand_over


def watched(self, handle, to):
    before = everything(self, to)
    done = real(self, handle, to)
    if spoil[0]:
        other = next(r for r, _ in before.values() if r.req.handle is not handle)
        c = next(
            c for c in other.cache if isinstance(getattr(c, "keys", None), mx.array)
        )
        c.keys = c.keys + 1
    differ = differences(before, everything(self, to))
    was = [(r.req.handle, w) for r, w in before.values()]
    moves.append(
        {
            "row": handle.name,
            "done": done,
            "arrays": {
                h.name: sum(isinstance(v, tuple) for v in w.values()) for h, w in was
            },
            "kinds": sorted(
                {
                    p.rsplit(".", 1)[-1]
                    for _, w in was
                    for p, v in w.items()
                    if isinstance(v, tuple)
                }
            ),
            "differ": {h.name: bad[:8] for h, bad in differ},
            "at": {h.name: len(h.generated) for h, _ in was},
        }
    )
    return done


def forget(runner):
    from yunshu_engine.blocks import window_store
    from yunshu_engine.round_driver import replay

    runner.release_held_decode()
    if runner.apc_manager is not None:
        runner.apc_manager.clear_tier("ram")
    window_store.clear()
    replay.clear()


def submit(runner, name, ids, n=N, **kw):
    event = threading.Event()
    event.work = WorkClass(0)
    job = runner._new_job(ids, max_tokens=n, cancel_event=event, **kw)
    job.name = name
    runner._submit(job)
    return job


def run(runner, prompts, plan=()):
    """The three replies (or fewer) and the token counts of all at each change of the rows that run."""
    forget(runner)
    jobs = {h: submit(runner, h, ids) for h, ids in prompts.items()}
    events, last, plan, wait = [], None, list(plan), None
    for _ in range(20000):
        if all(j.terminal for j in jobs.values()):
            break
        runner._drive_slice(resubmit=False)
        b, c = jobs.get("Bruno"), jobs.get("Clara")
        if plan and wait is None and not b.terminal and len(b.generated) >= plan[0]:
            b.moved_at = 0.0
            b.cancel_event.work.lower("user")
            wait = len(c.generated) + 40
        elif wait is not None and (c.terminal or len(c.generated) >= wait):
            b.moved_at = 0.0
            b.cancel_event.work.change(0)
            wait, plan = None, plan[1:]
        now = tuple(
            h
            for h, j in jobs.items()
            if not j.terminal and j.driver is runner.driver and j.generated
        )
        if now != last:
            events.append(
                {"rows": now, "at": {h: len(j.generated) for h, j in jobs.items()}}
            )
            last = now
    return {h: list(j.generated) for h, j in jobs.items()}, events


def level(runner, ids, own, other):
    """How level two next tokens are after ``ids``: logprob of each, read afresh."""
    forget(runner)
    job = submit(runner, "level", ids, 1, logprobs=True, top_logprobs=20)
    while not job.terminal:
        runner._drive_slice(resubmit=False)
    report = job.out.get()[1]
    top = {t["token_id"]: t["logprob"] for t in report["top_logprobs"]}
    return {
        "best": round(max(top.values()), 4),
        "alone": round(top.get(own, -99.0), 4),
        "here": round(top.get(other, -99.0), 4),
    }


def regret(runner, prompt, reply):
    forget(runner)
    job = submit(runner, "score", prompt + reply, 1, prompt_logprobs=1)
    while not job.terminal:
        runner._drive_slice(resubmit=False)
    entries = job.stats.prompt_logprobs[len(prompt) :]
    assert [e["token_id"] for e in entries] == reply
    each = [e["top_logprobs"][0]["logprob"] - e["logprob"] for e in entries]
    worst = max(range(len(each)), key=each.__getitem__)
    return {
        "mean": round(sum(each) / len(each), 5),
        "worst": round(each[worst], 4),
        "at": worst,
    }


def work(runner, tokenizer, found):
    executor, runner._executor = runner._executor, None
    try:
        prompts = {h: list(tokenizer.encode(STORY.format(h))) for h in NAMES}
        alone = {h: run(runner, {h: prompts[h]})[0][h] for h in NAMES}
        found["alone_repeats"] = {
            h: run(runner, {h: prompts[h]})[0][h] == alone[h] for h in NAMES
        }
        found["different_tokens"] = {h: len(set(t)) for h, t in alone.items()}
        found["regret_alone"] = {h: regret(runner, prompts[h], alone[h]) for h in NAMES}
        found["runs"] = []
        for plan in ((), (40, 120), (), (30, 90), (60, 150), (45, 100)):
            moves.clear()
            got, events = run(runner, prompts, plan)
            one = {
                "moves_at": plan,
                "moves": list(moves),
                "events": events,
                "replies": {},
                "regret": {h: regret(runner, prompts[h], got[h]) for h in NAMES},
            }
            for h in NAMES:
                at = next(
                    (
                        i
                        for i, (x, y) in enumerate(zip(got[h], alone[h], strict=False))
                        if x != y
                    ),
                    None,
                )
                if at is None:
                    one["replies"][h] = "same as alone"
                    continue
                before = [e for e in events if e["at"][h] <= at]
                one["replies"][h] = {
                    "leaves_at_token": at,
                    **level(
                        runner, prompts[h] + alone[h][:at], alone[h][at], got[h][at]
                    ),
                    "last_change_before": before[-1] if before else None,
                    "tokens_since_it": at - before[-1]["at"][h] if before else None,
                }
            found["runs"].append(one)
            print(json.dumps(one), flush=True)
        moves.clear()
        spoil[0] = True
        run(runner, prompts, (40,))
        spoil[0] = False
        found["a_changed_array_is_seen"] = any(m["differ"].get("Anna") for m in moves)
        done = [m for r in found["runs"] for m in r["moves"]]
        found["hand_overs"] = len(done)
        found["exact"] = len(done) >= 16 and all(
            m["done"] and not m["differ"] and len(m["at"]) == 3 for m in done
        )
    finally:
        runner._executor = executor


def test_a_move_beside_two_others_changes_no_state_and_costs_no_token_its_place(
    monkeypatch,
):
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = next(
        (
            p
            for p in (root / "tiny/qwen4_moe", root / "qwen4_moe")
            if list(p.glob("*.safetensors"))
        ),
        None,
    )
    if model is None:
        pytest.skip("tiny/qwen4_moe is not installed")
    from yunshu_engine.engine import Engine

    monkeypatch.setenv("YUNSHU_DRAFT", "mtp")
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setattr(br.PRESENCE, "YIELD_EVERY_S", 0.0)
    monkeypatch.setattr(RoundDriver, "hand_over", watched)
    found: dict = {}

    async def main():
        engine = Engine(str(model))
        await engine.start()
        try:
            runner = engine._batch_runner
            found["head"] = runner.driver.head is not None
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                runner._executor, work, runner, engine._tokenizer, found
            )
        finally:
            await engine.stop()

    with fixed_host(monkeypatch):
        asyncio.run(main())
    print("RESULT", json.dumps({k: v for k, v in found.items() if k != "runs"}))
    # ``alone_repeats`` is only printed: draft widths follow measured times, so even a row alone may take the other of two level tokens
    assert found["head"]
    assert min(found["different_tokens"].values()) >= 8, "a reply that proves little"
    assert found["a_changed_array_is_seen"]
    assert found["exact"], [
        m for r in found["runs"] for m in r["moves"] if m["differ"] or not m["done"]
    ]
    for one in found["runs"]:
        for name, reply in one["replies"].items():
            assert reply == "same as alone" or reply["best"] - reply["here"] <= LEVEL, (
                one["moves_at"],
                name,
                reply,
            )
    still = [*found["regret_alone"].values()]
    still += [
        r for one in found["runs"] if not one["moves"] for r in one["regret"].values()
    ]
    mean, worst = (
        2 * max(r["mean"] for r in still) + 0.002,
        max(r["worst"] for r in still) + 0.5,
    )
    for one in found["runs"]:
        for name, r in one["regret"].items():
            assert r["mean"] <= mean and r["worst"] <= worst, (
                one["moves_at"],
                name,
                r,
                mean,
                worst,
            )
