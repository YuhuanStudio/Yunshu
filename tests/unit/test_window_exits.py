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

from tests.support.driver_layers import assert_no_row_state

mx = pytest.importorskip("mlx.core")
# These real checkpoint cases rely on Metal for the load and multi-reply exit
# scenarios. File availability alone must not admit them into a CPU-only run.
pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="real checkpoint window exits need Metal"
)

from yunshu_verify import paths

# layer name -> the tiny checkpoint it serves
MODELS = {
    "generic": "gemma4",
    "dense": "qwen3dense",
    "qwen3_5": "qwen35",
    "flash_next": "flashnext",
}
# the layers whose checkpoint carries a head, and the setting that turns its drafts off
DRAFTING = {"flash_next": ("YUNSHU_MTP", "0"), "qwen3_5": ("YUNSHU_DRAFT", "off")}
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
    "stop_string",
    "memory_refused",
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
        self.drafted = 0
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
                self.drafted = max(self.drafted, driver.drafted)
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

    async def ask(self, who: str, max_tokens: int = LONG, stop=None) -> str:
        out = await self.engine.generate(
            messages=[{"role": "user", "content": PROMPTS[who]}],
            max_tokens=max_tokens,
            temperature=0.0,
            enable_thinking=False,
            ignore_eos=True,  # a tiny model may end its turn at once
            stop=stop,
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


async def _idle(driver) -> None:
    while driver.busy():
        await asyncio.sleep(0.01)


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
        run.driver_before_stop = run.driver
        await run.engine.stop()
        await asyncio.gather(first, second, return_exceptions=True)
        assert_no_row_state(run.driver_before_stop)
        return
    elif way == "stop_string":
        stop = next(
            s
            for i in range(4, len(solo["a"]) - 4)
            if "\ufffd" not in (s := solo["a"][i : i + 4])
        )
        remove = RoundDriver.remove

        def removed(driver, handle, **kw):
            run.fired += [run.who(r) for r in driver.rows if r.req.handle is handle]
            return remove(driver, handle, **kw)

        patch.setattr(RoundDriver, "remove", removed)
        a, b = await asyncio.gather(run.ask("a", stop=[stop]), run.ask("b"))
        assert a == solo["a"].split(stop)[0] and b == solo["b"]
        assert "a" in run.fired, (
            "the stop string did not take the row out of the driver"
        )
    elif way == "memory_refused":

        def gate(row, _tokens):
            if run.who(row) == "b" and not run.fired:
                run.fired.append("refused")
                return MemoryError("injected: no room for the next chunk")
            return None

        first = asyncio.ensure_future(run.ask("a", 400))  # still decoding beside b
        await run.reached.wait()
        for name in ("chunk", "idle_budget"):  # b's prompt takes several steps
            patch.setattr(run.driver, name, 16)
        # the runner sets the driver's gate again every round when it has a memory gate
        patch.setattr(run.engine._batch_runner, "_chunk_refusal", gate)
        patch.setattr(run.driver, "chunk_gate", gate)
        second = asyncio.ensure_future(run.ask("b"))
        got = await asyncio.gather(first, second, return_exceptions=True)
        assert got[0].startswith(solo["a"]) and run.fired, got
        assert isinstance(got[1], BaseException), got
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
    await _idle(run.driver)
    assert_no_row_state(run.driver)
    run.on_emit = None
    patch.undo()
    assert await run.ask("b") == solo["b"], "a request after it is not what it was"
    await _idle(run.driver)
    assert_no_row_state(run.driver)


def _pin_depth(monkeypatch) -> None:
    """Every round drafts one token: with a free depth the clock picks the window width, and another width moves the
    log-probabilities (B-528). Depth 1 equals the plain step bit for bit on this checkpoint."""
    from yunshu_engine.round_driver.driver import RoundDriver

    pick = RoundDriver._depths

    def one(driver, ready):
        pick(driver, ready)
        return [max(0, min(1, r.req.max_tokens - r.generated - 1)) for r in ready]

    monkeypatch.setattr(RoundDriver, "_depths", one)
    monkeypatch.setenv("YUNSHU_SPEC_COPY_ROWS", "0")  # copy windows are wider


def _on_engine(layer, monkeypatch, body) -> None:
    """Run ``body(run)`` on a started engine of the layer's tiny checkpoint."""
    from yunshu_engine.engine import Engine

    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / MODELS[layer]
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{MODELS[layer]} is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    # no head-against-plain measurement at the load: it takes seconds, remembers its verdict for the next case,
    # and on a tiny model picks plain, so every case after the first ran without the drafts it is about
    monkeypatch.setenv("YUNSHU_SPEC_CALIBRATE", "0")

    async def go() -> None:
        engine = Engine(str(model))
        await engine.start()
        try:
            # the run's own patches: a way undoes them, the test's settings stay
            with monkeypatch.context() as patch:
                await body(_Run(engine, patch))
        finally:
            await engine.stop()

    asyncio.run(go())


@pytest.mark.parametrize("way", EXITS)
@pytest.mark.parametrize("layer", sorted(MODELS))
def test_a_row_leaves(layer, way, monkeypatch):
    # every run starts cold: alone and beside others prefill the same way (the restored case is the cell below)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "0")
    # the load's memory probe (three 2048-token prefills, seconds a load on Qwen3.5) is measured only where a way
    # refuses memory: the refusal itself is injected, and no other way reads what the probe measures
    if way != "memory_refused":
        monkeypatch.setenv("YUNSHU_MEMORY_ADMISSION", "0")
    # a drafting row queues no next step, so there is none to settle: that way runs with drafts off
    drafting = layer in DRAFTING and way != "stop_in_settle"
    if drafting:
        _pin_depth(monkeypatch)
    elif layer in DRAFTING:
        monkeypatch.setenv(*DRAFTING[layer])

    async def body(run) -> None:
        solo = await run.learn()
        assert run.driver.layer.name == layer
        await asyncio.wait_for(_leave(run, way, solo), 60)
        if drafting:
            assert run.drafted, f"the {layer} rows did not draft"

    _on_engine(layer, monkeypatch, body)


@pytest.mark.parametrize("layer", sorted(MODELS))
def test_alone_cold_against_alone_restored(layer, monkeypatch):
    """The same prompt asked twice with the prefix cache on answers the same."""
    if layer in DRAFTING:
        _pin_depth(monkeypatch)  # only the restore may differ

    async def body(run) -> None:
        solo = await run.learn()
        for who in ("a", "b"):
            assert await run.ask(who) == solo[who], f"restored {who} differs from cold"

    _on_engine(layer, monkeypatch, body)
