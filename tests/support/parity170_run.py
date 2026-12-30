"""Serve one tiny checkpoint with the tree on PYTHONPATH and write down what it did: every logit the round driver drew from
(hashed), the tokens, the engagement and fallback counters, and the Python calls of a few decode steps. Run as a script, once
per tree (``test_model_class_parity.py``); imports nothing but ``yunshu_engine``.

  parity170_run.py MODEL DRAFT OUT.json     (DRAFT: "off" or "mtp"; needs Metal)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

TEXT = (
    "The lighthouse stood at the edge of the cliff, its white tower weathered by a hundred winters. "
    "Every evening the keeper climbed the spiral stairs, trimmed the wick, and watched the ships pass."
)
CALL_FIRST, CALL_STEPS = 6, 4


def main() -> None:
    model, draft, out = sys.argv[1:4]
    import mlx.core as mx
    import numpy as np

    from yunshu_engine import engagement, fallbacks, settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver import driver as rd
    from yunshu_engine.round_driver.allocate import CostCurve
    from yunshu_engine.round_driver.driver import Request
    from yunshu_engine.spec_schedule import NodeBudget

    # the draft depth follows measured cycle times: left at its priors, two runs of one tree take the same steps
    NodeBudget.observe = CostCurve.observe = lambda *a, **k: None

    settings.set_override("YUNSHU_APC_MEMORY_GB", 0.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    settings.set_override("YUNSHU_DRAFT", draft)
    settings.set_override("YUNSHU_SPEC_CALIBRATE", False)

    logits: list[str] = []
    calls: list[int] = []
    by: Counter[str] = Counter()
    step = [0]

    def seen(value) -> None:
        if value is not None:
            array = np.asarray(value.astype(mx.float32))
            logits.append(hashlib.sha256(array.tobytes()).hexdigest()[:16])

    real_logits, real_draw = rd.RoundDriver._logits, rd.RoundDriver._draw
    real_step = rd.RoundDriver._decode_step

    def logits_hook(self, hidden):
        value = real_logits(self, hidden)
        seen(value)
        return value

    def draw_hook(self, items, hidden, target_logits=None, **kwargs):
        seen(target_logits)
        return real_draw(self, items, hidden, target_logits, **kwargs)

    def step_hook(self):
        step[0] += 1
        if not CALL_FIRST <= step[0] < CALL_FIRST + CALL_STEPS:
            return real_step(self)
        count = [0]

        def profile(frame, event, arg):
            if event == "call":
                count[0] += 1
                code = frame.f_code
                by[f"{Path(code.co_filename).name}:{code.co_name}"] += 1

        sys.setprofile(profile)
        try:
            return real_step(self)
        finally:
            sys.setprofile(None)
            calls.append(count[0])

    rd.RoundDriver._logits = logits_hook
    rd.RoundDriver._draw = draw_hook
    rd.RoundDriver._decode_step = step_hook

    def serve(driver, tok, asks: list[tuple[str, int]]) -> list[list[int]]:
        """The rows of one batch through the driver by hand: no request reaches it on a clock's say."""
        got: list[list[int]] = [[] for _ in asks]
        for n, (prompt, length) in enumerate(asks):
            driver.add(Request(tok.encode(prompt), length, handle=n))
        while driver.busy():
            for event in driver.step():
                if event.fault is not None:
                    raise event.fault
                if event.token is not None:
                    got[event.handle].append(int(event.token))
                if (
                    event.finish is None
                    and len(got[event.handle]) >= asks[event.handle][1]
                ):
                    driver.remove(event.handle)
        return got

    async def run() -> dict:
        engine = Engine(model)
        await engine.start()
        engagement.reset()
        fallbacks.reset()
        logits.clear()
        step[0] = 0
        calls.clear()
        by.clear()
        try:
            driver, tok = engine._batch_runner.driver, engine._tokenizer
            # one long prompt (several prefill pieces), then four rows at once
            tokens = engine._executor.submit(
                serve, driver, tok, [(TEXT * 6, 32)]
            ).result()
            tokens += engine._executor.submit(
                serve, driver, tok, [(f"{n}: {TEXT}", 12) for n in range(4)]
            ).result()
        finally:
            await engine.stop()
        return {
            "tokens": tokens,
            "logits": logits,
            "engagement": {k: v["count"] for k, v in engagement.snapshot().items()},
            "fallbacks": {
                k: [v["count"], v["first"]]
                for k, v in sorted(fallbacks.counts().items())
            },
            "calls_per_step": sum(calls) / len(calls) if calls else 0,
            "calls_by": {k: v / max(len(calls), 1) for k, v in by.items()},
        }

    Path(out).write_text(json.dumps(asyncio.run(run()), indent=1))


if __name__ == "__main__":
    main()
