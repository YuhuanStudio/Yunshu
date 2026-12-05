"""kernels.select: the first matching impl wins, every decline is counted by (op, impl, reason), and a call no impl takes is a kernel fallback."""

from __future__ import annotations

from yunshu_engine import engagement, fallbacks
from yunshu_engine.kernels import select


def _fresh(op: str):
    select._RULES.pop(op, None)
    engagement.reset()
    fallbacks.reset()


def _count(name: str) -> int:
    return engagement.snapshot().get(name, {}).get("count", 0)


def test_first_accepting_impl_wins_and_declines_are_counted():
    _fresh("t.op")
    select.register(
        "t.op",
        "big",
        lambda shape, dtype, quant, device, **k: None if shape[0] >= 64 else "rows",
    )
    select.register("t.op", "small", lambda shape, dtype, quant, device, **k: None)
    assert select.select("t.op", (128,), None, (4, 64)) == ("big", "")
    assert select.select("t.op", (8,), None, (4, 64)) == ("small", "")
    assert _count("select.decline.t.op.big.rows") == 1
    assert _count("select.decline.t.op.small.rows") == 0
    assert "select_t.op" not in fallbacks.counts()


def test_no_impl_takes_the_call_is_a_fallback_with_the_last_reason():
    _fresh("t.op2")
    select.register("t.op2", "a", lambda shape, dtype, quant, device, **k: "bits")
    select.register("t.op2", "b", lambda shape, dtype, quant, device, **k: "k-tile")
    assert select.select("t.op2", (1, 2, 3), "bf16", (3, 64)) == ("stock", "k-tile")
    assert _count("select.decline.t.op2.a.bits") == 1
    assert _count("select.decline.t.op2.b.k-tile") == 1
    got = fallbacks.counts()["select_t.op2"]
    assert (
        got["count"] == 1
        and "k-tile" in str(got["first"])
        and "(1, 2, 3)" in str(got["first"])
    )


def test_unknown_op_declines_and_counts_as_fallback():
    _fresh("t.none")
    assert select.select("t.none", (1,), None, None) == ("stock", "no-impl")
    assert fallbacks.counts()["select_t.none"]["count"] == 1


def test_accepts_counts_a_decline_without_a_fallback():
    _fresh("t.acc")
    select.register(
        "t.acc",
        "x",
        lambda shape, dtype, quant, device, **k: (
            "no-nax" if "nax" not in device else None
        ),
    )
    assert not select.accepts("t.acc", "x", (1,), None, None, frozenset())
    assert select.accepts("t.acc", "x", (1,), None, None, frozenset({"nax"}))
    assert _count("select.decline.t.acc.x.no-nax") == 1
    assert "select_t.acc" not in fallbacks.counts()


def test_extra_flags_reach_the_rule_and_reregistering_replaces():
    _fresh("t.ex")
    select.register(
        "t.ex",
        "x",
        lambda shape, dtype, quant, device, *, tiled=False, **k: (
            None if tiled else "untiled"
        ),
    )
    assert select.accepts("t.ex", "x", (1,), None, None, frozenset(), tiled=True)
    select.register("t.ex", "x", lambda *a, **k: "never")
    assert select.impls("t.ex") == ("x",)
    assert not select.accepts("t.ex", "x", (1,), None, None, frozenset(), tiled=True)


def test_an_unregistered_impl_is_a_counted_decline():
    assert not select.accepts("t.never", "x", (1,), None, None)
    assert select.declines()[("t.never", "x", "unregistered")] >= 1
