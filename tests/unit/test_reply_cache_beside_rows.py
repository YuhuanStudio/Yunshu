"""B-538: a reply that finishes while another row decodes is stored like a lone one, so its follow-up resumes from
the reply's end; the stored arrays are the row's own (a later row takes its slot and changes nothing)."""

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
B = "delta epsilon zeta eta theta. " * 14
C = "iota kappa lambda mu. " * 9


async def _ask(engine, messages, max_tokens=12):
    return await engine.generate(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
        enable_thinking=False,
        ignore_eos=True,
    )


async def _conversation(engine, beside: bool):
    """Turn 1 of A (beside a long row, whose slot-mate then comes and goes), then turn 2: (reply 1, turn 2's result)."""
    long = None
    if beside:
        long = asyncio.ensure_future(
            _ask(engine, [{"role": "user", "content": B}], 600)
        )
        while not engine._batch_runner.driver.busy():
            await asyncio.sleep(0.005)
    first = await _ask(engine, A)
    assert engine._batch_runner.held_decode_bytes() > 0, "the reply was not kept"
    if long is not None:
        assert engine._batch_runner.driver.busy(), "the long row ended too early"
    await _ask(
        engine, [{"role": "user", "content": C}]
    )  # in both arms: it displaces the held reply
    then = [
        *A,
        {"role": "assistant", "content": first["text"]},
        {"role": "user", "content": "and then? " * 3},
    ]
    second = await _ask(engine, then)
    if long is not None:
        await long
    return first, second


@pytest.mark.parametrize("layer", sorted(MODELS))
def test_a_reply_finished_beside_a_row_is_resumed(layer, monkeypatch):
    from yunshu_engine.engine import Engine

    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / MODELS[layer]
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{MODELS[layer]} is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setenv("YUNSHU_MTP", "0")  # B-528: drafted widths follow the clock

    async def run(beside: bool):
        engine = Engine(str(model))
        await engine.start()
        try:
            await _ask(engine, [{"role": "user", "content": C}])  # first-use kernels
            return await _conversation(engine, beside)
        finally:
            await engine.stop()

    alone = asyncio.run(run(False))
    beside = asyncio.run(run(True))
    assert beside[1]["cached_tokens"] > 300, (alone[1], beside[1])
    if beside[0]["text"] != alone[0]["text"]:
        # the tiny random qwen3.5 answers another way beside a row on the M3, on integ without this change too: the
        # second prompts differ, so nothing more can be compared
        return
    # beside a row the queued next step is committed, so the stored reply may hold its last token too
    assert 0 <= beside[1]["cached_tokens"] - alone[1]["cached_tokens"] <= 1
    # the tiny gemma4's logits move by whole units when a prompt is prefilled in other spans (B-544), so its second
    # reply is no reference
    if layer != "generic":
        assert beside[1]["text"] == alone[1]["text"]
