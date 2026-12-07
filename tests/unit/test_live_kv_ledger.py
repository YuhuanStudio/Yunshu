"""The memory ledger's ``live_kv`` owner is the KV and recurrent state the round driver's rows hold right now, read from array
metadata (no counter on the decode path). On a tiny model it matches the allocator's active-memory delta of the rows, drops to
zero when the rows leave, and the ledger attributes it (so ``other`` does not carry it)."""

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_support import _tiny

mx = pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def tiny():
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    return _tiny()


def _active() -> int:
    import gc

    # a previous test's driver is cyclic garbage: freed inside the window it would shrink the delta
    gc.collect()
    mx.clear_cache()
    return int(mx.get_active_memory())


def _drive(d, steps):
    for _ in range(steps):
        if d.busy():
            d.step()


def _arrays() -> dict[int, object]:
    import gc

    return {id(o): o for o in gc.get_objects() if isinstance(o, mx.array)}


def _uncounted(d, before: set[int]) -> str:
    """The arrays created since ``before`` that ``live_kv_bytes`` does not count, grouped by shape / dtype with the
    types that refer to them (the diagnostic printed when the held bytes trail the allocator)."""
    import gc

    counted = {id(a) for a in d.live_kv_arrays()}
    seen: dict = {}
    for i, a in _arrays().items():
        if i in before or i in counted:
            continue
        owners = sorted(
            {type(r).__name__ for r in gc.get_referrers(a) if r is not seen}
        )[:4]
        key = (tuple(a.shape), str(a.dtype), tuple(owners))
        n, nb = seen.get(key, (0, 0))
        seen[key] = (n + 1, nb + int(a.nbytes))
    big = []
    import types

    def label(o):
        t = type(o).__name__
        if isinstance(o, dict):
            t += "{" + ",".join(sorted(map(str, o))[:6]) + "}"
        return t

    def holders(o, depth=0, seen_ids=None):
        seen_ids = seen_ids if seen_ids is not None else {id(o)}
        out = []
        for r in gc.get_referrers(o):
            if id(r) in seen_ids or isinstance(r, types.FrameType) or r is big:
                continue
            seen_ids.add(id(r))
            sub = holders(r, depth + 1, seen_ids) if depth < 3 else []
            out.append(label(r) + (" <- [" + "; ".join(sub) + "]" if sub else ""))
        return out[:4]

    for o in gc.get_objects():
        if type(o).__name__ in ("KVCache", "ArraysCache"):
            held = (
                getattr(o, "keys", None),
                getattr(o, "values", None),
                *(getattr(o, "cache", None) or ()),
            )
            nb = sum(
                int(a.nbytes)
                for a in held
                if isinstance(a, mx.array)
                and id(a) not in counted
                and id(a) not in before
            )
            if nb >= (64 << 10):
                big.append(
                    f"{type(o).__name__} {nb} B uncounted held by "
                    + " | ".join(holders(o))
                )
    lines = big + [
        f"{k}: {n} arrays, {nb} B"
        for k, (n, nb) in sorted(seen.items(), key=lambda kv: -kv[1][1])[:12]
    ]
    return "\n".join(lines)


def _rows(d, Request, tag: int):
    long_prompt = [(7 * i + 11 + tag) % 500 for i in range(900)]
    short_prompt = [(5 * i + 3 + tag) % 500 for i in range(40)]
    d.add(Request(long_prompt, 64, handle=10 * tag + 1))
    d.add(Request(short_prompt, 64, handle=10 * tag + 2))
    _drive(d, 12)  # both rows prefilled, joined and decoding
    assert len(d.rows) == 2


@pytest.mark.parametrize(
    "draft",
    [
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                strict=True,
                reason="5 MB not visible to Python: lazy-graph temporaries suspected, MS row (the step order is pinned: one decode "
                "step per prefill step; with the wall-clock decode credit the gap came and went with timing)",
            ),
        ),
        pytest.param(
            False,
            marks=pytest.mark.xfail(
                strict=False,
                reason="the allocator delta is process-wide: in a parallel run another fixture's freed buffers can land inside the "
                "measured window (ci-local 2026-12-07: held 3182592, delta -1039928); passes when the window is quiet",
            ),
        ),
    ],
)
def test_live_kv_matches_the_allocator_delta_of_the_rows(tiny, draft):
    """Warm-up request first (one-time allocations belong to no row), then two identical rounds of two rows: each round's
    held bytes equal the allocator's delta for it (the prompt-end replay blocks are not KV)."""
    from yunshu_engine.kernels import buffer_cache
    from yunshu_engine.kernels.tensorfold import lane_qmm
    from yunshu_engine.round_driver import replay
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    # The restore pool is process-wide and its limit is whatever an earlier test installed: a pooled set from the previous round
    # would be active memory in ``base`` that the next rows then adopt, so the delta would trail the held bytes (order-dependent).
    # No pool, no standing slots at the start and before each window: every row array is a fresh allocation inside it.
    buffer_cache.clear_restore_buffers()
    lm, drafter = tiny
    d = RoundDriver(
        lm,
        layer=layer_for(lm),
        drafter=drafter if draft else None,
        stop_tokens=set(),
        chunk=128,
    )
    # the decode credit is wall-clock service time: it changes which steps ran by the time of the measured window (and so which
    # lazy temporaries are alive). Pinned off, prefill and decode steps alternate, the same window every run.
    d._credit_prefill = lambda elapsed, was_decoding: None
    assert d.live_kv_bytes() == (0, 0)  # idle: nothing held
    _rows(d, Request, 0)
    while d.busy():
        d.step()
    for tag in (1, 2):  # the second round is the steady state
        replay.clear()
        buffer_cache.clear_restore_buffers()
        # the lane matmul keeps the last prefill pieces' inputs and group sums alive keyed by id (``_xs_cache``, the group-sum reuse):
        # activations, not row state, so they belong to neither ``held`` nor the replay blocks
        lane_qmm._xs_cache.clear()
        base = _active()
        before = set(_arrays())
        _rows(d, Request, tag)
        held, idle = d.live_kv_bytes()
        lane_qmm._xs_cache.clear()
        delta = _active() - base - replay.resident_bytes()
        assert held > 0 and idle >= 0
        # the rows' arrays are what the allocator holds for them, up to small per-row scratch (token buffers, logits)
        assert delta >= held * 0.98, (held, delta)
        gap = delta - held
        assert gap <= max(256 << 10, held // 20), (
            f"round {tag}: held {held} allocator delta {delta} (gap {gap}); arrays the ledger misses:\n"
            + _uncounted(d, before)
        )
        while d.busy():
            d.step()
        got = d.live_kv_bytes()
        assert got is not None and got[0] == 0, got  # an idle batch holds no KV


def test_the_ledger_attributes_live_kv_and_reports_unknown_without_a_source(
    monkeypatch,
):
    from yunshu_gateway import memory_ledger

    class Eng:
        is_loaded = True
        model_name = "m"

        def __init__(self, kv):
            self.kv = kv

        def live_kv_bytes(self):
            return self.kv

    led = memory_ledger.collect(None, Eng((6 << 30, 1 << 30)), "m")
    by = {(o["kind"], o["id"]): o for o in led["owners"]}
    kv = by[("live_kv", None)]
    assert kv["bytes"] == 6 << 30 and kv["idle_bytes"] == 1 << 30 and kv["source"]
    led = memory_ledger.collect(None, Eng(None), "m")
    by = {(o["kind"], o["id"]): o for o in led["owners"]}
    assert by[("live_kv", None)]["bytes"] is None  # a raced read is unknown, not zero
