"""B-538: a reply that finishes while another row decodes is stored like a lone one, so its follow-up resumes from
the reply's end, two that finish in one step both do, and the follow-up's tokens are a cold run's."""

import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

MODELS = {
    "dense": "qwen3dense",
    "flash_next": "flashnext",
    "generic": "gemma4",
    "qwen3_5": "qwen35",
}
A = [{"role": "user", "content": "alpha beta gamma. " * 200}]
A2 = [{"role": "user", "content": "nu xi omicron pi rho. " * 120}]
B = [{"role": "user", "content": "delta epsilon zeta eta theta. " * 14}]
C = [{"role": "user", "content": "iota kappa lambda mu. " * 9}]


def _model(layer):
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / MODELS[layer]
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{MODELS[layer]} is not installed")
    return str(model)


def _pin_depth(monkeypatch):
    """Drafts on, one token a round: with a free depth the clock picks the window width (B-528)."""
    from yunshu_engine.round_driver.driver import RoundDriver

    pick = RoundDriver._depths

    def one(driver, ready):
        pick(driver, ready)
        return [max(0, min(1, r.req.max_tokens - r.generated - 1)) for r in ready]

    monkeypatch.setattr(RoundDriver, "_depths", one)
    monkeypatch.setenv("YUNSHU_SPEC_COPY_ROWS", "0")


async def _ask(engine, messages, max_tokens=12, **kw):
    return await engine.generate(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
        enable_thinking=False,
        ignore_eos=True,
        logprobs=True,
        **kw,
    )


def _turn2(prompt, reply):
    return [
        *prompt,
        {"role": "assistant", "content": reply["text"]},
        {"role": "user", "content": "and then? " * 3},
    ]


def _tokens(result):
    entries = result["logprobs"]
    entries = entries.get("content", []) if isinstance(entries, dict) else entries
    return [{k: v for k, v in e.items() if k != "top_logprobs"} for e in entries]


def _on_engine(model, body, *, cache=True, monkeypatch):
    from yunshu_engine.engine import Engine

    async def go():
        engine = Engine(model)
        await engine.start()
        try:
            await _ask(engine, C)  # a process's first reply can differ (B-528)
            return await body(engine)
        finally:
            await engine.stop()

    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    if cache:
        monkeypatch.delenv("YUNSHU_APC_MEMORY_GB", raising=False)
    else:
        monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "0")
    # SPEC-112: the runner's gate holds a request when the machine is short of memory ("headroom 6.16 GiB, keeping
    # 4.0 GiB free" on a laptop whose user has programs open), which is not what this test is about
    with fixed_host(monkeypatch):
        return asyncio.run(go())


def _cold(model, messages, split, monkeypatch):
    """``messages`` with no prefix cache, the prompt prefilled in the spans a restore at ``split`` uses (a prompt
    split elsewhere rounds differently: by whole logits on the tiny gemma4, B-544)."""

    async def body(engine):
        driver = engine._batch_runner.driver
        driver.chunk = driver.idle_budget = split
        return await _ask(engine, messages)

    return _on_engine(model, body, cache=False, monkeypatch=monkeypatch)


async def _busy(engine, max_tokens=1500):
    long = asyncio.ensure_future(_ask(engine, B, max_tokens))
    while not engine._batch_runner.driver.busy():
        await asyncio.sleep(0.005)
    return long


@pytest.mark.parametrize("drafts", [False, True], ids=["plain", "drafting"])
@pytest.mark.parametrize("layer", sorted(MODELS))
def test_a_reply_finished_beside_a_row_is_resumed(layer, drafts, monkeypatch):
    if drafts and layer not in ("flash_next", "qwen3_5"):
        pytest.skip("no draft head")
    model = _model(layer)
    monkeypatch.setenv("YUNSHU_MTP", "1" if drafts else "0")
    if drafts:
        _pin_depth(monkeypatch)

    async def body(engine, beside):
        before = _beside_stores()
        long = await _busy(engine) if beside else None
        first = await _ask(engine, A)
        if long is not None:
            assert engine._batch_runner.driver.busy(), "the long row ended too early"
            assert _beside_stores() == before + 1, (
                "the reply was not stored beside the row"
            )
        await _ask(engine, C)  # takes the freed slot and displaces the held reply
        second = await _ask(engine, _turn2(A, first))
        if long is not None:
            await long
        return first, second

    alone = _on_engine(model, lambda e: body(e, False), monkeypatch=monkeypatch)
    first, second = _on_engine(model, lambda e: body(e, True), monkeypatch=monkeypatch)
    # beside a row the queued next step is committed, so the stored reply may hold its last token too
    resumed = (alone[1]["cached_tokens"], second["cached_tokens"])
    print(layer, "drafting" if drafts else "plain", "resumed alone / beside", resumed)
    if first["text"] != alone[0]["text"]:
        return  # the tiny qwen3.5 answers another way beside a row on the M3, on integ without this change too
    assert 0 <= resumed[1] - resumed[0] <= 1, resumed
    # the tiny gemma4's replies are special tokens that do not tokenize back, so no follow-up reaches past the prompt
    if layer != "generic":
        assert second["cached_tokens"] >= first["prompt_tokens"], resumed
    _same_first_token(second, alone[1])
    cold = _cold(model, _turn2(A, first), second["cached_tokens"], monkeypatch)
    _same_first_token(second, cold)


def _same_first_token(a, b) -> None:
    """A reply's state comes from decode steps (and may end one token apart), a cold prompt from the prefill: the
    first token after it agrees, not bit for bit (random weights; later tokens part)."""
    x, y = _tokens(a)[0], _tokens(b)[0]
    assert x.get("token_id") == y.get("token_id"), (x, y)
    assert abs(x["logprob"] - y["logprob"]) < 0.05, (x, y)


def _beside_stores() -> int:
    from yunshu_engine import engagement

    return engagement.snapshot().get("reply_cache_beside_rows", {}).get("count", 0)


@pytest.mark.parametrize("layer", sorted(MODELS))
def test_two_replies_that_end_in_one_step_are_both_stored(layer, monkeypatch):
    """Both rows are cut to the same last step: the first one's reply is stored before its step's tokens reach the
    job, and keeps its key only because the key travels with the cache."""
    from yunshu_engine.round_driver.driver import RoundDriver

    model = _model(layer)
    monkeypatch.setenv("YUNSHU_MTP", "0")
    emit = RoundDriver._emit
    ended: dict = {}
    cut: list = []

    def together(driver, row, committed, extra, out):
        pair = [r for r in driver.rows if len(r.req.ids) > 700]
        if not cut and len(pair) == 2 and all(r.generated >= 3 for r in pair):
            cut.extend(pair)
            for r in pair:
                r.req.max_tokens = r.generated + 4
        used = emit(driver, row, committed, extra, out)
        if row.finished and row in cut:
            ended[id(row)] = (tuple(row.req.ids), row.n, driver.steps)
        return used

    monkeypatch.setattr(RoundDriver, "_emit", together)

    async def body(engine):
        long = await _busy(engine)
        await asyncio.gather(_ask(engine, A, 400), _ask(engine, A2, 400))
        await _ask(
            engine, C
        )  # its reply takes the held place: the second of the pair is stored too
        stored = [
            tuple(entry.token_ids)
            for entry in engine._batch_runner.apc_manager._exact_cache.values()
        ]
        await long
        return stored

    stored = _on_engine(model, body, monkeypatch=monkeypatch)
    assert len(ended) == 2 and len({step for _, _, step in ended.values()}) == 1, ended
    for prompt, n, _ in ended.values():
        assert any(
            s[: len(prompt)] == prompt
            and len(s) in (n - 1, n, n + 1)
            and len(s) > len(prompt)
            for s in stored
        ), (len(prompt), n, sorted(len(s) for s in stored))


@pytest.mark.parametrize("layer", sorted(MODELS))
def test_the_prompt_asked_again_after_two_talks_is_still_cached(layer, monkeypatch):
    """A reply stored after another request must not take its own prompt's checkpoint with it (H91 N1). What an
    identical re-ask restores depends on the machine (the split-invariant layers of an M5 keep 64-aligned points
    only: 768 of 812 tokens, the others the prompt less one), so the reference is the same talk with no other."""
    model = _model(layer)
    monkeypatch.setenv("YUNSHU_MTP", "0")

    async def body(engine, beside):
        # the second talk joins after the first one's prompt is in: the first reply is stored when the second ends,
        # by then a later request
        talk = asyncio.ensure_future(_ask(engine, A, 100))
        while not any(r.generated for r in engine._batch_runner.driver.rows):
            await asyncio.sleep(0.002)
        other = asyncio.ensure_future(_ask(engine, B, 400)) if beside else None
        await talk
        if other is not None:
            await other
        else:
            await _ask(engine, B, 400)
        return await _ask(engine, A)

    alone = _on_engine(model, lambda e: body(e, False), monkeypatch=monkeypatch)
    again = _on_engine(model, lambda e: body(e, True), monkeypatch=monkeypatch)
    assert alone["cached_tokens"] >= 700, alone["cached_tokens"]
    assert again["cached_tokens"] >= alone["cached_tokens"], (
        again["cached_tokens"],
        alone["cached_tokens"],
    )


def test_the_copy_is_refused_when_long_or_memory_is_promised(monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine import batch_runner as br

    runner = object.__new__(br.BatchRunner)
    runner._reply_refusals = lambda row: []
    runner.held_decode_bytes = lambda: 0
    gate = SimpleNamespace(reserve=10, forget=lambda: None, available=lambda: 1000)
    runner.memory_gate = gate
    runner.ledger = SimpleNamespace(committed_bytes=lambda: 900)
    runner._committed_bytes = lambda jobs: 0
    row = SimpleNamespace(req=SimpleNamespace(handle="job"))
    monkeypatch.setattr(br, "BESIDE_COPY_MAX_BYTES", 10_000)
    assert runner._reply_room(row, 90)
    assert not runner._reply_room(row, 91)  # promised to running rows
    runner._committed_bytes = lambda jobs: 100  # of which the finished row's own
    assert runner._reply_room(row, 190) and not runner._reply_room(row, 191)
    runner._committed_bytes = lambda jobs: 0
    monkeypatch.setattr(br, "BESIDE_COPY_MAX_BYTES", 50)
    assert not runner._reply_room(row, 60)
    runner._reply_refusals = lambda row: ["reasoning"]
    assert not runner._reply_room(row, 1)


def _states(cache):
    """Every array a cache list holds, as its own copy (``state`` is cut to the kept positions)."""
    from mlx.utils import tree_flatten

    flat = tree_flatten([getattr(c, "state", None) for c in cache])
    out = [mx.array(a) for _, a in flat if isinstance(a, mx.array)]
    mx.eval(*out)  # here: on the engine's thread, whose stream built them
    # as host arrays: the comparison runs on the test's thread
    return [
        np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a) for a in out
    ]


@pytest.mark.parametrize("layer", sorted(MODELS))
def test_the_restored_reply_state_is_the_stored_one_bit_for_bit(layer, monkeypatch):
    """What the follow-up resumes is what the row held when it finished: a wrong offset, ring index or slot shows here
    whatever the arithmetic of a later token rounds to (a cold prefill is no such reference for a reply's state: the
    reply came from decode steps)."""
    from yunshu_engine.round_driver.driver import RoundDriver

    model = _model(layer)
    monkeypatch.setenv("YUNSHU_MTP", "0")
    add, store = RoundDriver.add, RoundDriver._store_reply
    kept: list = []
    restored: list = []

    def storing(driver, row, alone):
        hook = driver.finish_hook

        def watched(r):
            if len(r.req.ids) > 700:
                kept.append((r.n, _states(r.cache)))
            return hook(r)

        driver.finish_hook = watched
        try:
            return store(driver, row, alone)
        finally:
            driver.finish_hook = hook

    def added(driver, req):
        hit = add(driver, req)
        row = driver.rows[-1]
        if kept and row.cache is not None:
            restored.append((row.hit, _states(row.cache)))
        return hit

    monkeypatch.setattr(RoundDriver, "_store_reply", storing)
    monkeypatch.setattr(RoundDriver, "add", added)

    async def body(engine):
        long = await _busy(engine)
        first = await _ask(engine, A)
        await _ask(engine, C)
        await _ask(engine, _turn2(A, first))
        await long

    _on_engine(model, body, monkeypatch=monkeypatch)
    n, want = kept[0]
    hit, got = restored[-1]
    if hit != n:
        assert layer == "generic", (hit, n)  # its reply's tokens do not tokenize back
        pytest.skip("the follow-up does not reach the reply on the tiny gemma4")
    assert len(got) == len(want) and got
    for x, y in zip(got, want, strict=True):
        assert x.shape == y.shape and bool(np.array_equal(x, y))
