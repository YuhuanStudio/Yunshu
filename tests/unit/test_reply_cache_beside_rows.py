"""B-538: a reply that finishes while another row decodes is stored like a lone one, so its follow-up resumes from
the reply's end, two that finish in one step both do, and the follow-up's tokens are a cold run's."""

import asyncio
import os
from pathlib import Path

import pytest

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
    from yunshu_engine import engagement

    if drafts and layer not in ("flash_next", "qwen3_5"):
        pytest.skip("no draft head")
    model = _model(layer)
    monkeypatch.setenv("YUNSHU_MTP", "1" if drafts else "0")
    if drafts:
        _pin_depth(monkeypatch)

    async def body(engine):
        def beside_stores():
            return (
                engagement.snapshot().get("reply_cache_beside_rows", {}).get("count", 0)
            )

        before = beside_stores()
        long = await _busy(engine)
        first = await _ask(engine, A)
        assert engine._batch_runner.driver.busy(), "the long row ended too early"
        assert beside_stores() == before + 1, "the reply was not stored beside the row"
        await _ask(engine, C)  # takes the freed slot and displaces the held reply
        second = await _ask(engine, _turn2(A, first))
        await long
        return first, second

    first, second = _on_engine(model, body, monkeypatch=monkeypatch)
    # only the reply's checkpoint reaches past the first prompt
    assert second["cached_tokens"] >= first["prompt_tokens"], second["cached_tokens"]
    cold = _cold(model, _turn2(A, first), second["cached_tokens"], monkeypatch)
    assert _tokens(second) == _tokens(cold) or _close(second, cold), (second, cold)


def _close(a, b):
    """Same tokens, log-probabilities within bf16 rounding of the reply's state."""
    x, y = _tokens(a), _tokens(b)
    return len(x) == len(y) and all(
        s.get("token_id") == t.get("token_id")
        and abs(s["logprob"] - t["logprob"]) < 0.1
        for s, t in zip(x, y, strict=True)
    )


@pytest.mark.parametrize("layer", sorted(MODELS))
def test_two_replies_that_end_in_one_step_are_both_resumed(layer, monkeypatch):
    model = _model(layer)
    monkeypatch.setenv("YUNSHU_MTP", "0")

    async def body(engine):
        long = await _busy(engine)
        pair = asyncio.gather(_ask(engine, A, 200), _ask(engine, A2, 200))
        firsts = await pair
        seconds = [
            await _ask(engine, _turn2(p, r))
            for p, r in zip((A, A2), firsts, strict=True)
        ]
        await long
        return firsts, seconds

    firsts, seconds = _on_engine(model, body, monkeypatch=monkeypatch)
    for first, second in zip(firsts, seconds, strict=True):
        assert second["cached_tokens"] >= first["prompt_tokens"], second[
            "cached_tokens"
        ]


def test_the_copy_is_refused_when_long_or_memory_is_promised(monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine import batch_runner as br

    runner = object.__new__(br.BatchRunner)
    runner._reply_refusals = lambda row: []
    runner.held_decode_bytes = lambda: 0
    gate = SimpleNamespace(reserve=10, forget=lambda: None, available=lambda: 1000)
    runner.memory_gate = gate
    runner.ledger = SimpleNamespace(committed_bytes=lambda: 900)
    monkeypatch.setattr(br, "BESIDE_COPY_MAX_BYTES", 10_000)
    assert runner._reply_room(None, 90)
    assert not runner._reply_room(None, 91)  # promised to running rows
    monkeypatch.setattr(br, "BESIDE_COPY_MAX_BYTES", 50)
    assert not runner._reply_room(None, 60)
    runner._reply_refusals = lambda row: ["reasoning"]
    assert not runner._reply_room(None, 1)
