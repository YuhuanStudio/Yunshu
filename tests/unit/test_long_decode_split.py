"""CPU test of the category timers of scripts/research/long_decode_split.py."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "long_decode_split",
    Path(__file__).resolve().parents[2] / "scripts/research/long_decode_split.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_timed_sync_counts_only_when_gated_and_syncs_first():
    cat, calls, on = mod.Cat(), [], {"v": False}
    fn = mod.timed_sync(
        cat,
        lambda x: x + 1,
        lambda: on["v"],
        lambda: calls.append("sync"),
        lambda out: calls.append(("ready", out)),
    )
    assert fn(1) == 2 and cat.n == 0 and calls == []
    on["v"] = True
    assert fn(2) == 3 and cat.n == 1 and calls == ["sync", ("ready", 3)]


def test_summarize_takes_medians_in_ms():
    steps = [
        {"step": (0.010, 1)},
        {"step": (0.012, 1)},
        {"step": (0.011, 1), "gdn": (0.002, 30)},
    ]
    out = mod.summarize(steps)
    assert out["step"] == {"ms": 11.0, "calls": 1}
    assert out["gdn"] == {"ms": 2.0, "calls": 30}


def test_replay_us_uses_the_last_layers_and_the_median():
    ticks = iter([0.0, 0.010, 1.0, 1.030, 2.0, 2.020])
    out = mod.replay_us(
        lambda x: x,
        [(1,), (2,), (3,), (4,)],
        2,
        3,
        lambda r: None,
        clock=lambda: next(ticks),
    )
    # 10, 30, 20 ms over 2 layers: median 20 ms -> 10000 us a layer
    assert out == 10000.0


def test_top_byte_share_of_constant_values_is_one():
    assert mod.top_byte_share([1.0, 1.0, 1.0]) == 1.0
    assert mod.top_byte_share([1.0, -2.0]) == 0.5
