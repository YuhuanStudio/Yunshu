"""Every way a row leaves, on each layer's tiny checkpoint: no window stays open, and the other rows are unchanged.

One test per cell (exit way x layer) of the table in the one-path plan. Row A is made to leave; row B runs beside it
and must serve what it serves alone; so must a request made after. A layer's own commit / abort run underneath the
shared store (``DecodeSet.windows``).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_verify import paths

# layer name -> the tiny checkpoint it serves
MODELS = {
    "generic": "gemma4",
    "dense": "qwen3dense",
    "qwen3_5": "qwen35",
    "flash_next": "flashnext",
}
EXITS = (
    "finish",
    "stop_in_pipeline",
    "stop_in_settle",
    "cancel",
    "own_step_fails",
    "other_prefill_fails",
    "preempted",
    "unload",
    "row_fault",
    "abort_fails",
)
PROMPTS = {"a": "alpha beta gamma. " * 6, "b": "delta epsilon zeta eta theta. " * 14}
LONG, AT = 24, 5


class _Run:
    """One engine and the hooks one exit way needs."""

    def __init__(self, engine, monkeypatch):
        from yunshu_engine.round_driver.driver import RoundDriver

        self.engine, self.patch = engine, monkeypatch
        self.ids: dict[int, str] = {}  # prompt length -> "a" / "b"
        self.seen = {"a": 0, "b": 0}
        self.fired: list[str] = []
        self.reached = asyncio.Event()
        loop = asyncio.get_running_loop()
        emit = RoundDriver._emit

        def emitted(driver, row, committed, extra, out):
            who = self.who(row)
            stop = bool(
                who and self.on_emit is not None and self.on_emit(driver, row, who)
            )
            # no token of the tiny random model ends a reply by itself: only the way under test stops one
            stops = driver.stop_tokens
            driver.stop_tokens = {committed[0]} if stop else set()
            try:
                used = emit(driver, row, committed, extra, out)
            finally:
                driver.stop_tokens = stops
            if who == "a" and row.generated >= AT:
                loop.call_soon_threadsafe(self.reached.set)
            return used

        self.on_emit = None
        monkeypatch.setattr(RoundDriver, "_emit", emitted)

    def who(self, row) -> str | None:
        return self.ids.get(len(row.req.ids))

    @property
    def driver(self):
        return self.engine._batch_runner.driver

    async def ask(self, who: str, max_tokens: int = LONG) -> str:
        out = await self.engine.generate(
            messages=[{"role": "user", "content": PROMPTS[who]}],
            max_tokens=max_tokens,
            temperature=0.0,
            enable_thinking=False,
            ignore_eos=True,  # a tiny model may end its turn at once
        )
        return out["text"]

    async def learn(self) -> dict[str, str]:
        """Each prompt's solo reply, and the prompt lengths the rows are told apart by."""
        from yunshu_engine.round_driver.driver import RoundDriver

        solo = {}
        for who in ("a", "b"):
            await self.ask(
                who
            )  # B-528: a process's first reply can differ from all later ones
        for who in ("a", "b"):
            lengths: list[int] = []
            emit = RoundDriver._emit

            def note(driver, row, *a, _lengths=lengths, _emit=emit):
                _lengths.append(len(row.req.ids))
                return _emit(driver, row, *a)

            with self.patch.context() as m:
                m.setattr(RoundDriver, "_emit", note)
                solo[who] = await self.ask(who)
            # the row before may still emit (its reply ends above the driver before the driver drops it)
            self.ids[next(n for n in lengths if n not in self.ids)] = who
        assert len(self.ids) == 2
        self.reached.clear()
        return solo


async def _leave(run: _Run, way: str, solo: dict[str, str]) -> None:
    """Run A and B and make A leave by ``way``; assert what B got."""
    from yunshu_engine import batch_runner
    from yunshu_engine.constraint_eos import GrammarDeadEndError
    from yunshu_engine.round_driver.driver import RoundDriver

    patch = run.patch
    if way == "finish":
        a, b = await asyncio.gather(run.ask("a", AT), run.ask("b"))
        assert b == solo["b"]
    elif way == "stop_in_pipeline":

        def stop(driver, row, who):
            return who == "a" and row.generated == AT

        run.on_emit = stop
        a, b = await asyncio.gather(run.ask("a"), run.ask("b"))
        assert b == solo["b"] and a != solo["a"]
    elif way == "stop_in_settle":
        settling: list[bool] = []
        settle = RoundDriver._settle_ahead

        def settled(driver):
            settling.append(True)
            try:
                return settle(driver)
            finally:
                settling.clear()

        def stop(driver, row, who):
            if who == "a" and settling and row.generated >= AT:
                run.fired.append("settle")
                return True
            return False

        patch.setattr(RoundDriver, "_settle_ahead", settled)
        run.on_emit = stop
        first = asyncio.ensure_future(run.ask("a"))
        await run.reached.wait()
        b = await run.ask("b")  # its join settles the step A has queued
        await first
        assert b == solo["b"] and run.fired, "A did not finish inside a settle"
    elif way == "cancel":
        first = asyncio.ensure_future(run.ask("a"))
        second = asyncio.ensure_future(run.ask("b"))
        await run.reached.wait()
        first.cancel()
        assert await second == solo["b"]
    elif way in ("own_step_fails", "abort_fails"):
        forward = RoundDriver._forward

        def failing(driver, rows, lens, tokens):
            out = forward(driver, rows, lens, tokens)
            if not run.fired and any(
                run.who(r) == "a" and r.generated >= AT for r in rows
            ):
                run.fired.append("forward")
                if way == "abort_fails":

                    def broken():
                        raise RuntimeError("the abort itself fails")

                    patch.setattr(driver.batch, "abort", broken)
                raise RuntimeError("injected decode failure")
            return out

        patch.setattr(RoundDriver, "_forward", failing)
        got = await asyncio.gather(run.ask("a"), run.ask("b"), return_exceptions=True)
        assert run.fired and isinstance(got[0], BaseException), got
    elif way in ("other_prefill_fails", "preempted"):
        step = RoundDriver._prefill_step

        def prefill(driver, waiting, decoding):
            mine = [r for r in waiting if run.who(r) == "b"]
            if mine and not run.fired:
                run.fired.append(way)
                if way == "preempted":
                    driver.remove(mine[0].req.handle)  # what _preempted does to a row
                    return []
                driver._prefill_open = [type("I", (), {"row": mine[0]})()]
                raise RuntimeError("injected prefill failure")
            return step(driver, waiting, decoding)

        first = asyncio.ensure_future(run.ask("a"))
        await run.reached.wait()
        patch.setattr(RoundDriver, "_prefill_step", prefill)
        second = asyncio.ensure_future(run.ask("b"))
        assert await first == solo["a"] and run.fired
        second.cancel()
        await asyncio.gather(second, return_exceptions=True)
    elif way == "unload":
        first = asyncio.ensure_future(run.ask("a"))
        second = asyncio.ensure_future(run.ask("b"))
        await run.reached.wait()
        batch = run.driver.batch
        await run.engine.stop()
        await asyncio.gather(first, second, return_exceptions=True)
        assert not batch.windows
        return
    elif way == "row_fault":
        real = batch_runner._row_fault

        def fault(job):
            if (
                not run.fired
                and run.ids.get(len(job.ids)) == "a"
                and run.reached.is_set()
            ):
                run.fired.append("fault")
                return GrammarDeadEndError("injected dead end")
            return real(job)

        patch.setattr(batch_runner, "_row_fault", fault)
        got = await asyncio.gather(run.ask("a"), run.ask("b"), return_exceptions=True)
        assert run.fired and "injected dead end" in str(got[0]), got
        assert got[1] == solo["b"]
    assert not run.driver.batch.windows, "a window stayed open"
    run.on_emit = None
    patch.undo()
    assert await run.ask("b") == solo["b"], "a request after it is not what it was"


def _on_engine(layer, monkeypatch, body) -> None:
    """Run ``body(run)`` on a started engine of the layer's tiny checkpoint."""
    from yunshu_engine.engine import Engine

    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / MODELS[layer]
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{MODELS[layer]} is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")

    async def go() -> None:
        engine = Engine(str(model))
        await engine.start()
        try:
            await body(_Run(engine, monkeypatch))
        finally:
            await engine.stop()

    asyncio.run(go())


@pytest.mark.parametrize("way", EXITS)
@pytest.mark.parametrize("layer", sorted(MODELS))
def test_a_row_leaves(layer, way, monkeypatch):
    # every run starts cold: alone and beside others prefill the same way (the restored case is the cell below)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "0")
    if layer == "flash_next":
        # B-528: with drafts on the depth follows the wall clock, and another window width moves the
        # log-probabilities; the lane's failed round is its own cell (test_dflash_window_cells)
        monkeypatch.setenv("YUNSHU_MTP", "0")

    async def body(run) -> None:
        solo = await run.learn()
        assert run.driver.layer.name == layer
        await asyncio.wait_for(_leave(run, way, solo), 60)

    _on_engine(layer, monkeypatch, body)


B522 = "B-522: a short restored prefix changes the answer"


@pytest.mark.parametrize(
    "layer",
    [
        pytest.param(x, marks=pytest.mark.xfail(reason=B522, strict=False))
        if x == "flash_next"
        else x
        for x in sorted(MODELS)
    ],
)
def test_alone_cold_against_alone_restored(layer, monkeypatch):
    """B-522: the same prompt asked twice with the prefix cache on answers the same."""
    if layer == "flash_next":
        monkeypatch.setenv("YUNSHU_MTP", "0")  # B-528: only the restore may differ

    async def body(run) -> None:
        solo = await run.learn()
        for who in ("a", "b"):
            assert await run.ask(who) == solo[who], f"restored {who} differs from cold"

    _on_engine(layer, monkeypatch, body)
