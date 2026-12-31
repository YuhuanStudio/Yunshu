"""A reply that stops while the next plain step is already queued: what is stored past the normal finish.

The queued forward's input is the last emitted token. Dense and generic rows do not undo it (``DecodeSet.drop_open``),
so their stored reply cache may hold that token's position. It must then be exactly what a continued decode writes
there: the next turn reads it as that token.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths

# real checkpoints from disk: minutes a case on the CPU, past every limit
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

PROMPT = (
    "List the planets in order of distance from the sun, then say which is largest. "
    * 6
)


def _run(model: str, max_tokens: int, stop_at: int | None, monkeypatch) -> dict:
    """One greedy reply; ``stop_at``: the reply's token of that index (0-based) is a stop token, whatever it is (a tiny
    random model repeats its tokens, so no id marks a position)."""
    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver

    seen: dict = {"stored": [], "dropped": 0, "layer": None}
    init, close, store = (
        RoundDriver.__init__,
        RoundDriver._close_open,
        BatchRunner._store_decode_cache,
    )

    def built(self, *a, **kw):
        init(self, *a, **kw)
        seen["layer"] = self.layer.name

    emit = RoundDriver._emit

    def emitted(self, row, committed, extra, out):
        if row.generated != stop_at:
            return emit(self, row, committed, extra, out)
        stops = self.stop_tokens
        self.stop_tokens = stops | {committed[0]}
        try:
            return emit(self, row, committed, extra, out)
        finally:
            self.stop_tokens = stops

    def closed(self, survivors):
        seen["dropped"] += bool(self._open and not survivors)
        return close(self, survivors)

    def stored(group, job, caches=None, *a, **kw):
        ok = store(group, job, caches, *a, **kw)
        held = next(
            int(c.offset) for c in caches if getattr(c, "keys", None) is not None
        )
        kv = []
        for c in caches:
            if getattr(c, "keys", None) is None:
                continue
            pair = [
                c.keys[..., :held, :].astype(mx.float32),
                c.values[..., :held, :].astype(mx.float32),
            ]
            mx.eval(pair)
            kv.append([np.array(x) for x in pair])
        ids = [int(t) for t in job.ids]
        seen["stored"].append(
            {
                "ok": ok,
                "held": held,
                "prompt": ids,
                "generated": [int(t) for t in job.generated],
                "kv": kv,
            }
        )
        return ok

    monkeypatch.setattr(RoundDriver, "__init__", built)
    monkeypatch.setattr(RoundDriver, "_close_open", closed)
    monkeypatch.setattr(RoundDriver, "_emit", emitted)
    monkeypatch.setattr(BatchRunner, "_store_decode_cache", staticmethod(stored))
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")

    async def go() -> None:
        engine = Engine(model)
        await engine.start()
        try:
            await engine.generate(
                messages=[{"role": "user", "content": PROMPT}],
                max_tokens=max_tokens,
                temperature=0.0,
                enable_thinking=False,
            )
            deadline = time.monotonic() + 20
            while not seen["stored"] and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
        finally:
            await engine.stop()

    with fixed_host(monkeypatch):
        asyncio.run(go())
    monkeypatch.undo()
    assert seen["stored"], f"no reply cache was stored ({seen['layer']})"
    return {**seen["stored"][-1], "dropped": seen["dropped"], "layer": seen["layer"]}


@pytest.mark.parametrize("name", ["qwen3dense", "generic"])
def test_the_position_a_dropped_step_leaves_is_the_last_tokens_own(name, monkeypatch):
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / name
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{name} is not installed")
    long = _run(str(model), 24, None, monkeypatch)
    reply = long["generated"]
    at = 6
    stopped = _run(str(model), 24, at, monkeypatch)
    print(
        f"\n{name}: layer={stopped['layer']} dropped={stopped['dropped']} held={stopped['held']} "
        f"prompt={len(stopped['prompt'])} reply={len(stopped['generated'])}"
    )
    assert stopped["generated"] == reply[: at + 1], "the stop token ended the reply"
    assert stopped["dropped"] >= 1, (
        "a queued step was dropped, or this test shows nothing"
    )
    tokens = stopped["prompt"] + stopped["generated"]
    # exact per layer: the generic row keeps the dropped step's position (the stop token), the dense slots copy row.n
    kept = {"generic": len(tokens), "dense": len(tokens) - 1}[stopped["layer"]]
    assert stopped["held"] == kept
    held = stopped["held"]
    assert long["held"] >= held
    for (k_stop, v_stop), (k_long, v_long) in zip(
        stopped["kv"], long["kv"], strict=True
    ):
        assert np.array_equal(k_stop, k_long[..., :held, :]), (
            "keys differ from a continued decode"
        )
        assert np.array_equal(v_stop, v_long[..., :held, :]), (
            "values differ from a continued decode"
        )
