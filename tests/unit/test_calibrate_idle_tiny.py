"""The head-against-plain measurement on a real engine (B-557; tiny Qwen3.5 checkpoint with an MTP head, Metal).

The load returns before any pass, a request made meanwhile is served and the pass gives way, the measurement then
finishes alone (nothing of its own counts as other work), and its verdict is what the next engine loads with."""

import asyncio
import os
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.fixed_host import fixed_host
from yunshu_engine import paths as engine_paths  # noqa: E402
from yunshu_engine import spec_calibrate  # noqa: E402
from yunshu_verify import paths  # noqa: E402

MODEL = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY)) / "tiny" / "qwen35"

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or not (MODEL / "config.json").is_file(),
    reason="needs Metal and tiny/qwen35",
)


def test_the_load_does_not_measure_and_the_idle_measurement_completes(
    tmp_path, monkeypatch, caplog
):
    from yunshu_engine.engine import Engine

    monkeypatch.setattr(engine_paths, "home", lambda: tmp_path)
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setattr(Engine, "_calibration_idle_s", 0.5)

    async def ask(engine) -> str:
        got = await engine.generate(
            messages=[{"role": "user", "content": "alpha beta gamma. " * 6}],
            max_tokens=24,
            temperature=0.0,
            enable_thinking=False,
            ignore_eos=True,
        )
        return got["text"]

    async def go() -> None:
        engine = Engine(str(MODEL))
        await engine.start()
        try:
            assert engine._calibration is not None and not engine._calibration.done()
            assert spec_calibrate.remembered(str(MODEL)) == (None, False)
            assert engine.spec_state() == {"mode": "mtp", "measured": False}
            await asyncio.sleep(1.0)  # into the first pass
            await ask(engine)  # served beside it: the pass is stopped and taken again
            await asyncio.wait_for(engine._calibration, 300)
            verdict, current = spec_calibrate.remembered(str(MODEL))
            assert current and verdict in ("mtp", "none")
            mode = "mtp" if verdict == "mtp" else "off"
            assert engine.spec_state() == {"mode": mode, "measured": True}
            await ask(engine)
        finally:
            await engine.stop()
        second = Engine(str(MODEL))
        await second.start()
        try:
            assert second._calibration is None
            assert second.spec_state() == {"mode": mode, "measured": True}
        finally:
            await second.stop()

    with (
        caplog.at_level("INFO", logger="yunshu_engine.engine"),
        fixed_host(monkeypatch),
    ):
        asyncio.run(go())
    line = next(
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("spec calibration:")
    )
    print(line)
    assert " 0 pass(es) given way" not in line
