"""kernels.moe_rows grouping rules that need no GPU: what may be stacked across rows, the row cap that keeps a stacked call
below the SwitchGLU sort threshold, and the structure round trip."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import engagement, fallbacks
from yunshu_engine.kernels import moe_rows


class A:
    """A stand-in array: shape and dtype are all the stacking rules read."""

    def __init__(self, *shape):
        self.shape = tuple(shape)
        self.dtype = "bf16"
        self.ndim = len(shape)


def test_a_one_position_one_row_call_is_stackable():
    sig = moe_rows.call_signature(
        (A(1, 1, 8),), {"residual": (A(1, 1, 4, 8), A(1, 1, 4))}
    )
    assert not isinstance(sig, str)
    spec, leaves = sig
    assert len(leaves) == 3
    rebuilt = moe_rows.unflatten(spec, [object(), object(), object()])
    assert (
        isinstance(rebuilt[1]["residual"], tuple) and len(rebuilt[1]["residual"]) == 2
    )


def test_declined_calls_name_their_reason():
    assert moe_rows.call_signature((A(1, 3, 8),), {}) == "not_one_position"
    assert moe_rows.call_signature((A(2, 1, 8),), {}) == "not_one_row"
    assert moe_rows.call_signature((A(1, 1, 8), A(4, 1)), {}) == "not_one_row"
    assert moe_rows.call_signature((), {}) == "no_array"
    assert (
        moe_rows.call_signature((A(1, 1, 8),), {"x": [1, 2], "y": {}})
        != "unhashable_argument"
    )
    assert (
        moe_rows.call_signature((A(1, 1, 8), object()), {"d": {"a": slice}})
        != "unhashable_argument"
    )
    assert moe_rows.call_signature((A(1, 1, 8), [[]]), {}) != "unhashable_argument"


def test_non_array_arguments_are_part_of_the_structure():
    a = moe_rows.call_signature((A(1, 1, 8),), {"mode": "decode"})
    b = moe_rows.call_signature((A(1, 1, 8),), {"mode": "decode"})
    c = moe_rows.call_signature((A(1, 1, 8),), {"mode": "other"})
    assert a[0] == b[0] and a[0] != c[0]


def test_row_cap_keeps_the_routes_of_a_call_below_the_sort_threshold():
    def mod(k, gate_k=None):
        return SimpleNamespace(
            top_k=k, gate=SimpleNamespace(top_k=gate_k), switch_mlp=object()
        )

    assert (
        moe_rows.row_cap(mod(8)) == 7
    )  # 8 routes x 7 rows = 56 < 64; 8 rows would sort
    assert moe_rows.row_cap(mod(4)) == 8  # capped at MAX_ROWS
    assert moe_rows.row_cap(mod(6)) == 8
    assert moe_rows.row_cap(mod(32)) == 1
    assert (
        moe_rows.row_cap(SimpleNamespace(gate=SimpleNamespace(num_experts_per_tok=8)))
        == 7
    )
    assert moe_rows.row_cap(SimpleNamespace()) == 1  # unknown top-k: never stacked
    for k in range(1, 64):
        assert (
            moe_rows.row_cap(mod(k)) * k < moe_rows.SORT_AT
            or moe_rows.row_cap(mod(k)) == 1
        )


def test_a_decline_is_counted_with_its_reason():
    engagement.reset()
    fallbacks.reset()
    moe_rows.decline("not_one_row")
    assert engagement.snapshot()["moe_rows_declined_not_one_row"]["count"] == 1
    assert "moe_rows_not_one_row" in fallbacks.counts()


def test_sparse_moe_is_found_by_structure():
    moe = SimpleNamespace(switch_mlp=object(), gate=object(), top_k=2)
    assert moe_rows.is_sparse_moe(moe)
    assert not moe_rows.is_sparse_moe(
        SimpleNamespace(switch_mlp=object(), gate=object())
    )  # no top-k
    assert not moe_rows.is_sparse_moe(
        SimpleNamespace(gate=object(), top_k=2)
    )  # no routed experts


def test_row_cap_reads_the_threshold_from_the_experts_own_source():
    def block(experts, k):
        return SimpleNamespace(top_k=k, gate=object(), switch_mlp=experts)

    class Low:  # minimax_m3_vl style: sorts from 6 routes
        def __call__(self, x, indices):
            do_sort = indices.size >= 6
            return do_sort

    class Mid:  # mistral_large4 style: 32
        def __call__(self, x, indices):
            do_sort = indices.size >= 32
            return do_sort

    class Opaque:  # readable source, no threshold named
        def __call__(self, x, indices):
            return x

    assert moe_rows.sort_threshold(block(Low(), 8)) == 6
    assert moe_rows.row_cap(block(Low(), 8)) == 1  # solo already sorts: never stack
    assert moe_rows.row_cap(block(Low(), 1)) == 5
    assert moe_rows.row_cap(block(Mid(), 4)) == 7  # 7 x 4 = 28 < 32
    assert moe_rows.row_cap(block(Opaque(), 4)) == 1


def test_row_cap_matches_the_installed_upstream_switch_modules():
    from mlx_lm.models.switch_layers import SwitchGLU
    from mlx_vlm.models.minimax_m3_vl.language import MiniMaxPackedSwitchGLU
    from mlx_vlm.models.mistral_large4.language import Experts

    def block(cls, k):
        return SimpleNamespace(top_k=k, gate=object(), switch_mlp=cls.__new__(cls))

    assert moe_rows.sort_threshold(block(SwitchGLU, 8)) == 64
    assert moe_rows.row_cap(block(SwitchGLU, 8)) == 7
    assert moe_rows.sort_threshold(block(MiniMaxPackedSwitchGLU, 8)) == 6
    assert moe_rows.row_cap(block(MiniMaxPackedSwitchGLU, 8)) == 1
    assert moe_rows.sort_threshold(block(Experts, 8)) == 32
    assert moe_rows.row_cap(block(Experts, 8)) == 3  # 3 x 8 = 24 < 32


def test_a_streamed_switch_takes_the_sort_threshold_of_the_switch_it_wraps():
    class Resident:
        def __call__(self, x, indices):
            do_sort = indices.size >= 64
            return x, do_sort

    class Streamed:  # expert_stream.StreamedSwitch: no sort constant of its own
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, x, indices):
            return self.inner(x, indices)

    moe = SimpleNamespace(
        top_k=8, gate=SimpleNamespace(), switch_mlp=Streamed(Resident())
    )
    assert moe_rows.row_cap(moe) == 7


def test_the_sort_threshold_is_read_from_source_once_per_class(monkeypatch):
    """row_cap runs at every park (per layer, per row, per step): the source of a class is read once, not per call."""
    import inspect

    class Experts:  # the stock threshold, named in the source
        def __call__(self, x, indices):
            do_sort = indices.size >= 64
            return do_sort

    moe_rows._THRESHOLDS.clear()
    reads = []
    real = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda f: reads.append(f) or real(f))
    moe = SimpleNamespace(top_k=8, gate=object(), switch_mlp=Experts())
    assert [moe_rows.row_cap(moe) for _ in range(50)] == [7] * 50
    assert len(reads) == 1, "inspect.getsource ran again for a class already read"


def test_per_instance_subclasses_share_one_threshold_entry_and_a_patched_call_is_read_again(
    monkeypatch,
):
    """``blocks.owned`` swaps every module to its own subclass: the cache is per upstream ``__call__``, not per instance class."""
    import inspect

    class Experts:
        def __call__(self, x, indices):
            do_sort = indices.size >= 64
            return do_sort

    moe_rows._THRESHOLDS.clear()
    reads = []
    real = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda f: reads.append(f) or real(f))
    for _ in range(10):
        sub = type("Owned", (Experts,), {})  # a fresh subclass per module
        moe = SimpleNamespace(top_k=8, gate=object(), switch_mlp=sub())
        assert moe_rows.row_cap(moe) == 7
    assert len(reads) == 1 and len(moe_rows._THRESHOLDS) == 1

    def patched(self, x, indices):
        do_sort = indices.size >= 32
        return do_sort

    Experts.__call__ = patched
    moe = SimpleNamespace(
        top_k=8, gate=object(), switch_mlp=type("Owned", (Experts,), {})()
    )
    assert moe_rows.row_cap(moe) == 3  # the patched constant, not the stale 64
