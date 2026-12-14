"""run_sliced: one long aux call becomes several short MLX tasks (fairness with decode rounds), same output."""

from __future__ import annotations

import asyncio
import contextlib
import time

from yunshu_engine.engine_work import run_sliced


class _Eng:
    def __init__(self):
        self.calls: list[int] = []

    async def run_on_mlx(self, fn, *args, workspace=0):
        self.calls.append(len(args[0]))
        await asyncio.sleep(0)  # a decode round can run here
        return fn(*args)


def _fn(part):
    time.sleep(0.01 * len(part))
    return [x * 2 for x in part]


def test_off_is_one_task():
    e = _Eng()
    out = asyncio.run(run_sliced(e, _fn, list(range(8)), slice_ms=0))
    assert out == [x * 2 for x in range(8)] and e.calls == [8]


def test_sliced_same_output_several_tasks_bounded_slices():
    e = _Eng()
    items = list(range(40))
    out = asyncio.run(run_sliced(e, _fn, items, slice_ms=50))
    assert out == [x * 2 for x in items]
    assert len(e.calls) > 3 and e.calls[0] == 1
    assert max(e.calls) <= 8  # ~50 ms / 10 ms per item, with scheduling noise


def test_a_decode_round_runs_between_slices():
    e = _Eng()
    order: list[str] = []

    async def main():
        async def decode():
            for _ in range(5):
                order.append("round")
                await asyncio.sleep(0.02)

        t = asyncio.create_task(decode())
        await run_sliced(
            e,
            lambda p: (order.append("slice"), _fn(p))[1],
            list(range(20)),
            slice_ms=30,
        )
        await t

    asyncio.run(main())
    first_slice = order.index("slice")
    assert "round" in order[first_slice:-1] and order.count("slice") > 2


def test_cancel_stops_between_slices():
    e = _Eng()

    async def main():
        t = asyncio.create_task(run_sliced(e, _fn, list(range(100)), slice_ms=20))
        await asyncio.sleep(0.1)
        t.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await t
        n = len(e.calls)
        await asyncio.sleep(0.2)
        return n, len(e.calls)

    n, m = asyncio.run(main())
    assert n == m and n < 100


def test_slice_ms_defaults_to_the_setting(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "15")
    e = _Eng()
    out = asyncio.run(run_sliced(e, _fn, list(range(8))))
    assert out == [x * 2 for x in range(8)] and len(e.calls) > 1


def test_slice_ms_default_is_40(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.delenv("YUNSHU_AUX_SLICE_MS", raising=False)
    assert float(settings.get("YUNSHU_AUX_SLICE_MS")) == 40.0
    spec = (
        settings.REGISTRY["YUNSHU_AUX_SLICE_MS"]
        if hasattr(settings, "REGISTRY")
        else None
    )
    assert spec is None or spec.stability != "experimental"
