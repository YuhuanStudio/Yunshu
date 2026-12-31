"""A paused background row goes on exactly where it stopped, on real checkpoints.

Each case runs one background request alone, then again with an interactive request arriving at a chosen point: in the
middle of its prefill, or in its decode with a verify window (or a queued step) behind it. "change": it began as an
interactive request and is told to wait at that point, and is wanted again a few steps later. The background row must stand
still while the other one runs, and its tokens must be those of the undisturbed run. Needs the tiny Qwen4 with its MTP
head and Qwen3.5-0.8B (MTP head, or a small random DFlash2 drafter built here); each is skipped where absent.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.dflash_dir import write_dflash_drafter
from yunshu_engine import batch_runner as br
from yunshu_engine import memory_admission
from yunshu_engine.serving.work_scheduler import WorkClass
from yunshu_verify import paths

QWEN35, QWEN4 = "Qwen3.5-0.8B-MLX-bf16", "tiny/qwen4_moe"
TOKENS = 64


@pytest.fixture(autouse=True, scope="module")
def nothing_stays_installed():
    """A real engine puts its kernels into the model classes: the tests after this file meet them as they were."""
    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.arch.qwen4.kernels import qwen4_moe_prefill
    from yunshu_engine.blocks import mlp
    from yunshu_engine.kernels import install_registry

    before, state = dict(mlp._PROVIDERS), dict(qwen4_moe_prefill._STATE)
    yield
    install_registry.restore_all()
    if qwen4_moe_prefill._STATE["installed"] and not state["installed"]:
        block = qwen4_first_module("language").Qwen4ExpSparseMoeBlock
        block.__call__ = qwen4_moe_prefill._STATE["original"]
        del block.OWNS_ROUTED_SPAN
        qwen4_moe_prefill._STATE.update(state)
    mlp._PROVIDERS.clear()
    mlp._PROVIDERS.update(before)


def _checkpoint(name: str) -> Path | None:
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    for candidate in (root / name, root / Path(name).name):
        if list(candidate.glob("*.safetensors")):
            return candidate
    return None


def _job(runner, ids, priority, **kw):
    event = threading.Event()
    event.work = WorkClass(priority)
    job = runner._new_job(ids, max_tokens=TOKENS, cancel_event=event, **kw)
    runner._submit(job)
    return job


def _tokens(job) -> list[int]:
    out, seen = [], []
    while not job.out.empty():
        item = job.out.get()
        if item is br._DONE:
            if (
                seen and seen[0] is not None
            ):  # the requeued row asks for logprobs, the other request does not
                _tokens.tops = seen
            return out
        if isinstance(item, BaseException):
            raise item
        out.append(item[0])
        seen.append(item[1])
    raise AssertionError("no end")


def _pin_depth(monkeypatch) -> None:
    """Every round drafts one token: with a free depth the clock picks the window width (B-528), and another width moves
    a near-tied token in a run that shares nothing with this one."""
    from yunshu_engine.round_driver.driver import RoundDriver

    pick = RoundDriver._depths

    def one(driver, ready):
        pick(driver, ready)
        return [max(0, min(1, r.req.max_tokens - r.generated - 1)) for r in ready]

    monkeypatch.setattr(RoundDriver, "_depths", one)
    monkeypatch.setenv("YUNSHU_SPEC_COPY_ROWS", "0")


# Qwen4's prefill is not split-invariant: a row that gave its memory back reads its prompt's tail in other pieces (B-602),
# so its later state is the same quality, not the same bits. Where the two runs part, their distributions over the next
# token must still be about one: KL over the likely tokens (measured on Qwen4-35B, 12-25: 0 before the part, 0.03 nats at
# it, where the two tokens had been exactly tied).
PARTED_KL = 0.1


def _same_distribution(alone, got, alone_tops, got_tops, point) -> None:
    at = next(i for i, (a, b) in enumerate(zip(alone, got, strict=False)) if a != b)
    a, b = (
        {x["token_id"]: x["logprob"] for x in tops[at]["top_logprobs"]}
        for tops in (alone_tops, got_tops)
    )
    kl = sum(math.exp(a[t]) * (a[t] - b[t]) for t in a if t in b)
    assert abs(kl) <= PARTED_KL, (point, at, kl)


def _row(runner, job):
    driver = job.driver
    rows = driver.rows if driver is not None else []
    return next((r for r in rows if r.req.handle is job), None)


def _reached(runner, job, point: str) -> bool:
    row = _row(runner, job)
    if row is None:
        return False
    if point == "prefill":
        return not job.stats.t_first and 0 < row.done < len(job.ids)
    driver = job.driver
    windows = driver.drafted > 0 or driver._open
    return bool(job.stats.generated >= 8 and windows)


def _drive(runner, job, limit=5000):
    for _ in range(limit):
        if job.terminal:
            return
        runner._drive_slice(resubmit=False)
    raise AssertionError("the request did not end")


def _forget_everything(runner):
    """Every run starts cold: a restored prefix would be another computation."""
    from yunshu_engine.blocks import window_store
    from yunshu_engine.round_driver import replay

    runner.release_held_decode()
    if runner.apc_manager is not None:
        runner.apc_manager.clear_tier("ram")
    window_store.clear()
    replay.clear()


def _prompts(tokenizer, length: int) -> tuple[list[int], list[int]]:
    """Varied text, so that the reply is not one token over and over."""
    from scripts.research.qwen4_spec67_paths import document

    def ids(text: str) -> list[int]:
        return list(tokenizer.encode(text))

    ask = ids("\nRetell the archive above as a story with new names and places:\n")
    text = ids(document("Archive.", 7, length // 8))
    assert len(text) >= length
    return text[: length - len(ask)] + ask, ids(document("Letters.", 8, 6))


def _run(runner, ids, chat_ids, point, how, sampling) -> tuple[list[int], list[int]]:
    _forget_everything(runner)
    background = _job(runner, ids, 0 if how == "change" else -1, **sampling)
    chat = None
    if point is not None:
        for _ in range(5000):
            if _reached(runner, background, point):
                break
            assert not background.terminal, f"the run never reached {point}"
            runner._drive_slice(resubmit=False)
        else:
            raise AssertionError(f"the run never reached {point}")
        if how == "requeue":
            with br.PRESENCE.hold():
                runner._drive_slice(resubmit=False)
            assert _row(runner, background) is None and not background.terminal
        if how == "change":
            background.cancel_event.work.lower("user")
            chat = _job(runner, chat_ids, 0)
            runner._drive_slice(resubmit=False)  # it moves, and does nothing else
            assert background.driver is runner._background_driver
        driver = runner._background_driver
        before = (background.stats.generated, driver.steps)
        at = _row(runner, background)
        print(
            f"{how} in {point}: {at.done if at else 0} of {len(ids)} prompt tokens, {before[0]} generated, "
            f"{driver.drafted} drafted, step queued: {driver._open}"
        )
        chat = chat or _job(runner, chat_ids, 0)
        _drive(runner, chat)
        assert (background.stats.generated, driver.steps) == before, "it was not paused"
        if how == "change":
            for _ in range(3):
                runner._drive_slice(resubmit=False)
            _comes_back(runner, background)
    _drive(runner, background)
    return _tokens(background), _tokens(chat) if chat is not None else []


def _comes_back(runner, background) -> None:
    """Wanted again, asked for once. One request changes sides once a second at most: until then its row goes on where it is,
    and when the second is over it moves by itself. A small model would end its reply within that second, and on a busy machine
    two slices take longer than it (12-25, load 80), so here it is an hour that passes after two slices (``mac``; test_can_wait lets
    the real second pass by the clock)."""
    background.moved_at = time.monotonic()
    sent = background.stats.generated
    background.cancel_event.work.change(0)
    for _ in range(2):
        runner._drive_slice(resubmit=False)
        assert background.terminal or background.driver is runner._background_driver
    background.moved_at -= br.MOVE_EVERY_S
    if not background.terminal:
        runner._drive_slice(resubmit=False)
        assert background.terminal or background.driver is runner.driver, (
            "it did not come back"
        )
    there = background.stats.generated
    print(
        f"wanted again: {there - sent} tokens before it was back, ended before: {background.terminal}"
    )
    BACK.append(not background.terminal and background.driver is runner.driver)


BACK: list[bool] = []  # of each change: whether the row came back before it ended

CASES = [
    (QWEN35, "mtp"),
    (QWEN35, "dflash"),
    (QWEN35, "off"),
    (QWEN4, "mtp"),
]


class Mac:
    """The memory reading and the pace the engine gets: a Mac with room, whatever the machine of the test is doing. Several workers with a
    model each make a 36 GB one swap; requests are then held, as they should be, and a test that counts slices saw rows
    that did not move and requests that did not end (12-25). ``swapping``: it is that machine."""

    swapping = False

    def __init__(self, monkeypatch):
        def host(admission):
            admission._swap_floor = 0
            used = (1 << 30) if self.swapping else 0
            return memory_admission.HostMemory(64 << 30, 40 << 30, used)

        monkeypatch.setattr(memory_admission.HostAdmission, "host", host)
        monkeypatch.setattr(br, "MOVE_EVERY_S", 3600.0)


@pytest.fixture
def mac(monkeypatch):
    return Mac(monkeypatch)


def _with_engine(model, work) -> None:
    """``work(runner, tokenizer)`` on the engine's thread, which drives the slices itself."""
    from yunshu_engine.engine import Engine

    def alone(runner, tokenizer):
        executor, runner._executor = runner._executor, None
        try:
            work(runner, tokenizer)
        finally:
            runner._executor = executor

    async def main():
        engine = Engine(str(model))
        await engine.start()
        try:
            runner = engine._batch_runner
            await asyncio.get_running_loop().run_in_executor(
                runner._executor, alone, runner, engine._tokenizer
            )
        finally:
            await engine.stop()

    asyncio.run(main())


@pytest.mark.parametrize("name,draft", CASES, ids=[f"{n[:7]}-{d}" for n, d in CASES])
def test_a_paused_row_continues_with_the_same_tokens(
    name, draft, tmp_path, monkeypatch, mac
):
    model = _checkpoint(name)
    if model is None:
        pytest.skip(f"{name} is not installed")
    BACK.clear()
    setting = draft
    if draft == "dflash":
        setting = str(write_dflash_drafter(model, tmp_path / "drafter"))
    monkeypatch.setenv("YUNSHU_DRAFT", setting)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setattr(br.PRESENCE, "YIELD_EVERY_S", 0.0)
    _pin_depth(monkeypatch)

    def all_runs(runner, tokenizer):
        ids, chat_ids = _prompts(tokenizer, 2 * runner.driver.idle_budget + 77)
        for sampling in ({}, {"temperature": 0.8, "top_p": 0.95, "seed": 5}):
            sampling = {**sampling, "logprobs": True, "top_logprobs": 20}
            alone, _ = _run(runner, ids, chat_ids, None, "", sampling)
            alone_tops = _tokens.tops
            again, _ = _run(runner, ids, chat_ids, None, "", sampling)
            assert alone == again, "the run does not repeat itself: no baseline"
            assert len(alone) >= 16 and len(set(alone)) >= 8, (
                "a reply that proves little"
            )
            driver = runner._background_driver
            assert (driver.head is not None) == (draft == "mtp")
            assert (driver.dflash is not None) == (draft == "dflash")
            assert (driver.drafted > 0) == (draft != "off")
            replies = []
            for point, how in (
                ("prefill", "pause"),
                ("decode", "pause"),
                ("prefill", "requeue"),
                ("decode", "requeue"),
                ("prefill", "change"),
                ("decode", "change"),
            ):
                got, reply = _run(runner, ids, chat_ids, point, how, sampling)
                if got != alone and how == "requeue" and name == QWEN4:
                    _same_distribution(alone, got, alone_tops, _tokens.tops, point)
                else:
                    assert got == alone, (point, how, sampling)
                replies.append(reply)
            assert all(reply == replies[0] for reply in replies)
        assert any(BACK), "no row came back before its end"

    _with_engine(model, all_runs)


@pytest.mark.parametrize("name,draft", CASES, ids=[f"{n[:7]}-{d}" for n, d in CASES])
def test_a_row_held_for_memory_ends_with_the_same_tokens(
    name, draft, tmp_path, monkeypatch, mac
):
    """The Mac swaps for a moment while a running row is told to wait and a person asks: whoever is held goes on when it is over,
    and the row's tokens are those of the undisturbed run."""
    model = _checkpoint(name)
    if model is None:
        pytest.skip(f"{name} is not installed")
    setting = draft
    if draft == "dflash":
        setting = str(write_dflash_drafter(model, tmp_path / "drafter"))
    monkeypatch.setenv("YUNSHU_DRAFT", setting)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setattr(br.PRESENCE, "YIELD_EVERY_S", 0.0)
    _pin_depth(monkeypatch)
    scores = {"logprobs": True, "top_logprobs": 20}

    def to_the_end(runner, job):
        end = time.monotonic() + 30  # a held request looks again by the clock
        while not job.terminal:
            assert time.monotonic() < end, "the request did not end"
            runner._drive_slice(resubmit=False)

    def held(runner, tokenizer):
        ids, chat_ids = _prompts(tokenizer, 2 * runner.driver.idle_budget + 77)
        alone, _ = _run(runner, ids, chat_ids, None, "", scores)
        alone_tops = _tokens.tops
        for point in ("prefill", "decode"):
            _forget_everything(runner)
            row = _job(runner, ids, 0, **scores)
            while not _reached(runner, row, point):
                assert not row.terminal
                runner._drive_slice(resubmit=False)
            mac.swapping = True
            row.cancel_event.work.lower("user")
            chat = _job(runner, chat_ids, 0)
            until = time.monotonic() + 0.5
            waited = False
            while time.monotonic() < until:
                runner._drive_slice(resubmit=False)
                waited = waited or bool(chat.mem_held_at or row.mem_held_at)
            assert waited, "nothing was held: this proves nothing"
            mac.swapping = False
            to_the_end(runner, chat)
            to_the_end(runner, row)
            assert _tokens(chat)
            got = _tokens(row)
            if got != alone and name == QWEN4:
                _same_distribution(alone, got, alone_tops, _tokens.tops, point)
            else:
                assert got == alone, point

    _with_engine(model, held)
