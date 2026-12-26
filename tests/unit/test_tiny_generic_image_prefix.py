"""B-491 on the real engine: a generic-layer VLM (tiny Gemma 4) keeps its prefix when a new picture arrives, and two
different pictures never share a state.

The row's media are keyed by their content at their own positions (``media_keys``), so this loads a checkpoint and looks
at what a request restores, on the model's own cache classes.

A restored prompt is compared with the cold one by the K/V behind the prefill, in fp32. Not by the reply: this tiny model's
logits are capped at 30, more than a thousand of them reach the cap in bf16, and the token is the lowest id among them. A
prompt read in other pieces differs in the last bits, which picks another token without anything being wrong (B-583)."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from pathlib import Path

import pytest

from tests.support.fixed_host import fixed_host
from tests.support.tf32 import without_tf32
from yunshu_verify import paths

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

SYSTEM = "You drive an app. " * 60
TEXT = "Here is the screen. " * 30


def _image(seed: int) -> dict:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (448, 280), (255, 255, 255))
    ImageDraw.Draw(img).rectangle(
        (10 * seed, 20, 10 * seed + 120, 200), fill=(20, 80, 160)
    )
    buf = io.BytesIO()
    img.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def _conversation(*images: int) -> list[list[dict]]:
    """The prompt of every turn: one picture and the same words per turn."""
    history = [{"role": "system", "content": SYSTEM}]
    turns = []
    for seed in images:
        history.append(
            {"role": "user", "content": [_image(seed), {"type": "text", "text": TEXT}]}
        )
        turns.append(list(history))
        history.append({"role": "assistant", "content": "Done."})
    return turns


@without_tf32  # M5 NAX: fp32 matmul in TF32 differs more between splits than the tolerance
def test_a_new_picture_keeps_the_prefix_and_another_picture_never_shares_it(
    monkeypatch,
):
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "gemma4"
    if not model.is_dir():
        model = root / "tiny" / "gemma4"
    if not (model / "processor_config.json").is_file():
        pytest.skip("tiny/gemma4 is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setattr(
        "yunshu_engine.batch_runner.BatchRunner._shed_under_pressure", lambda self: None
    )
    monkeypatch.setattr(
        "yunshu_engine.apc_manager.YunshuAPCManager._memory_headroom",
        lambda self: 64 << 30,
    )

    from mlx.utils import tree_map

    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver

    held: list = []  # K/V of the last layer, all positions, at a request's first token
    emit = RoundDriver._emit

    def emitted(driver, row, *a):
        if row.generated == 0 and not held:
            cell = row.cache[-1]
            assert cell.offset == len(row.req.ids)
            held.append(mx.concatenate([cell.keys, cell.values])[..., : cell.offset, :])
            mx.eval(held)
        return emit(driver, row, *a)

    monkeypatch.setattr(RoundDriver, "_emit", emitted)

    async def run():
        engine = Engine(str(model))
        await engine.start()
        loop = asyncio.get_running_loop()

        def widen():
            def wide(a):
                return (
                    a.astype(mx.float32) if mx.issubdtype(a.dtype, mx.floating) else a
                )

            engine._model.update(tree_map(wide, engine._model.parameters()))
            mx.eval(engine._model.parameters())

        await loop.run_in_executor(engine._executor, widen)

        async def ask(messages):
            held.clear()
            out = await engine.generate(
                messages=messages,
                max_tokens=4,
                temperature=0.0,
                enable_thinking=False,
            )
            return out["cached_tokens"], out["prompt_tokens"], held[0]

        async def clear():
            await asyncio.sleep(
                0.5
            )  # a store that follows the reply must land before it is dropped
            await loop.run_in_executor(engine._executor, engine._apc_backend.clear)

        try:
            turns = _conversation(1, 2, 3)
            warm = [await ask(t) for t in turns]
            other = _conversation(1, 2, 7)[-1]  # the same words, another third picture
            swapped = await ask(other)
            first = _conversation(7)[
                0
            ]  # another first picture: only the system text is common
            fresh = await ask(first)
            cold = []
            for messages in [*turns, other, first]:
                await clear()
                cold.append(await ask(messages))
        finally:
            await engine.stop()
        return warm, swapped, fresh, cold

    with fixed_host(monkeypatch):
        warm, swapped, fresh, cold = asyncio.run(run())
    cached = [w[0] for w in warm]
    prompt = [w[1] for w in warm]
    assert [c[0] for c in cold] == [0] * len(cold), cold
    # each turn restores the turn before it, up to the last boundary in front of the new picture
    assert cached[0] == 0 and cached[1] > 0 and cached[2] > cached[1], (cached, prompt)
    assert cached[2] > prompt[0], (cached, prompt)
    # another third picture: at most what stands in front of it, so no more than the second prompt
    assert 0 < swapped[0] <= prompt[1], (swapped, prompt)
    assert fresh[0] < prompt[0] - (prompt[1] - prompt[0]) // 2, (fresh, prompt)
    # what every position holds: the same as cold, whatever part of it was restored
    for got, want in zip([*warm, swapped, fresh], cold, strict=True):
        assert _apart(got[2], want[2]) < 0.02, (got[0], got[1])
    # the scale: another third picture alone moves it far more, so a state shared by mistake would show
    assert _apart(cold[2][2], cold[3][2]) > 0.2


def _apart(a, b) -> float:
    assert a.shape == b.shape
    return float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item())
