"""Rows in lockstep share one dense projection call; each row's result equals the one-row call, and rows that diverge neither deadlock nor mix."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("greenlet")

from yunshu_engine.kernels import row_lockstep, window_rows  # noqa: E402


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    from yunshu_engine.blocks import linear as shared_linear
    from yunshu_engine.kernels.omlx import row_exact_qmv

    monkeypatch.setattr(
        shared_linear, "_QUANTIZED_LINEAR", row_exact_qmv.quantized_linear
    )
    monkeypatch.setattr(
        shared_linear, "_QUANTIZED_SUPPORTED", row_exact_qmv.row_supported
    )
    window_rows.install()
    calls: list[int] = []

    def fake(w, x, bias=None):  # the GPU kernel is stood in for by the stock matmul per row (CPU)
        calls.append(int(x.shape[0]))
        rows = [x[i : i + 1] @ w.T for i in range(x.shape[0])]
        if bias is not None:
            rows = [r + bias for r in rows]
        return mx.concatenate(rows, axis=0)

    monkeypatch.setattr(row_lockstep, "rows_matmul", fake)
    for k in row_lockstep.STATS:
        row_lockstep.STATS[k] = 0
    yield calls
    window_rows.uninstall()


def _lin(n=16, k=128):  # K < 16 N: the split-K stock GEMV is not repeated by the row kernel (row_lockstep.supported)
    lin = nn.Linear(k, n, bias=False)
    lin.weight = lin.weight.astype(mx.bfloat16)
    return lin


def test_rows_park_and_share_one_call(_installed):
    lin = _lin()
    xs = [mx.random.normal((1, 1, 128)).astype(mx.bfloat16) for _ in range(3)]
    ref = [lin(x) for x in xs]
    out = row_lockstep.run_rows([lambda x=x: lin(x) for x in xs])
    assert _installed == [3]  # one shared call for three rows
    for a, b in zip(out, ref, strict=True):
        assert a.shape == b.shape and bool(mx.array_equal(a, b))
    assert row_lockstep.STATS["rows_shared"] == 3


def test_biased_projection_rows_park_and_share_one_call(_installed):
    lin = nn.Linear(128, 16, bias=True)
    lin.weight = lin.weight.astype(mx.bfloat16)
    lin.bias = lin.bias.astype(mx.bfloat16)
    xs = [mx.random.normal((1, 1, 128)).astype(mx.bfloat16) for _ in range(3)]
    out = row_lockstep.run_rows([lambda x=x: lin(x) for x in xs])
    assert _installed == [3]  # the bias rides in the shared call
    assert row_lockstep.STATS["rows_shared"] == 3 and all(o.shape == (1, 1, 16) for o in out)


def test_a_float_bias_that_is_not_bf16_is_not_shared(_installed):
    lin = nn.Linear(128, 16, bias=True)
    lin.weight = lin.weight.astype(mx.bfloat16)  # the bias stays float32
    xs = [mx.random.normal((1, 1, 128)).astype(mx.bfloat16) for _ in range(2)]
    row_lockstep.run_rows([lambda x=x: lin(x) for x in xs])
    assert _installed == [] and row_lockstep.STATS["rows_shared"] == 0


def test_a_row_alone_takes_the_stock_path(_installed):
    lin = _lin()
    x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    (out,) = row_lockstep.run_rows([lambda: lin(x)]) or [None]
    assert _installed == [] and bool(mx.array_equal(out, lin(x)))


def test_diverging_rows_do_not_deadlock_or_mix(_installed):
    a, b = _lin(), _lin()
    x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    # row 0 calls a then b; row 1 calls b only: they meet at b
    out = row_lockstep.run_rows([lambda: a(x), lambda: b(x)])
    assert len(out) == 2 and bool(mx.array_equal(out[1], b(x)))


def test_an_error_in_a_row_propagates_and_clears_the_run(_installed):
    lin = _lin()
    x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)

    def boom():
        lin(x)
        raise RuntimeError("row failed")

    with pytest.raises(RuntimeError, match="row failed"):
        row_lockstep.run_rows([boom, lambda: lin(x)])
    assert row_lockstep._RUN is None


def test_the_round_driver_flag_time_rows_alone_does_not_block_lockstep():
    from types import SimpleNamespace

    from yunshu_engine.round_driver.generic import GenericBatch

    b = object.__new__(GenericBatch)
    b.lm = SimpleNamespace()
    b.hiddens = []
    b.time_rows = (
        True  # the driver sets it for every multi-row round of a family with ngram caps
    )
    b.rows = [
        SimpleNamespace(ngram=None, req=None),
        SimpleNamespace(ngram=None, req=None),
    ]
    assert _refusal(b, [1, 1], False) is None
    b.rows[0].ngram = object()  # a drafter row is timed on its own: per-row path
    assert _refusal(b, [1, 1], False) == "row_timing"


def test_quantized_rows_park_and_share_one_call(_installed, monkeypatch):
    shared: list[int] = []

    def fake_q(
        module, xs
    ):  # the GPU row-exact qmv is stood in for by the stock call per row
        shared.append(int(xs.shape[0]))
        return mx.concatenate([module(xs[i : i + 1]) for i in range(xs.shape[0])])

    monkeypatch.setattr(row_lockstep, "_quantized_rows", fake_q)
    q = nn.QuantizedLinear(256, 64, bias=False, group_size=64, bits=4)
    q.scales = q.scales.astype(mx.bfloat16)
    q.biases = q.biases.astype(mx.bfloat16)
    xs = [mx.random.normal((1, 1, 256)).astype(mx.bfloat16) for _ in range(3)]
    ref = [q(x) for x in xs]
    out = row_lockstep.run_rows([lambda x=x: q(x) for x in xs])
    assert shared == [3]
    assert (
        row_lockstep.STATS["q_shared_calls"] == 1
        and row_lockstep.STATS["q_rows_shared"] == 3
    )
    for a, b in zip(out, ref, strict=True):
        assert a.shape == b.shape and bool(mx.array_equal(a, b))


def test_a_layout_the_row_exact_kernel_cannot_take_is_declined_and_counted(
    _installed, monkeypatch
):
    from yunshu_engine import fallbacks

    monkeypatch.setattr(
        row_lockstep, "_quantized_rows", lambda m, xs: pytest.fail("shared")
    )
    q = nn.QuantizedLinear(
        256, 64, bias=False, group_size=64, bits=2
    )  # 2-bit: not in the kernel's bit widths
    q.scales = q.scales.astype(mx.bfloat16)
    q.biases = q.biases.astype(mx.bfloat16)
    xs = [mx.random.normal((1, 1, 256)).astype(mx.bfloat16) for _ in range(2)]
    before = fallbacks.counts().get("row_lockstep_quantized_layout", {}).get("count", 0)
    out = row_lockstep.run_rows([lambda x=x: q(x) for x in xs])
    assert all(bool(mx.array_equal(a, q(x))) for a, x in zip(out, xs, strict=True))
    assert fallbacks.counts()["row_lockstep_quantized_layout"]["count"] > before
    assert row_lockstep.STATS["q_declined"] >= 2


# 2/3-bit affine transcribes only the K % 512 qmv_fast layout, so those bit widths pair with K in (512, 1024, 4096) only
_GUARD_LAYOUTS = [
    (bits, group, k)
    for bits in (2, 3, 4, 5, 6, 8)
    for group in (32, 64, 128)
    for k in (256, 512, 1024, 4096)
    if not (bits in (2, 3) and k % 512)
]


@pytest.mark.parametrize("bits, group, k", _GUARD_LAYOUTS)
def test_guard_no_decline_on_a_supported_layout(bits, group, k):
    """CI guard: every layout the row-exact kernel claims (affine 4/5/6/8 bit, group 32/64/128, K not 64/128) is eligible and
    never counted as declined; a change to either side that opens a gap fails here."""
    q = nn.QuantizedLinear(k, 64, bias=False, group_size=group, bits=bits)
    q.scales = q.scales.astype(mx.bfloat16)
    q.biases = q.biases.astype(mx.bfloat16)
    x = mx.zeros((1, 1, k), dtype=mx.bfloat16)
    before = row_lockstep.STATS["q_declined"]
    assert row_lockstep.quantized_eligible(q, x)
    assert row_lockstep.STATS["q_declined"] == before


@pytest.mark.parametrize(
    "model_type", ["qwen3_5", "gemma4", "glm5_next", "deepseek_v4", None]
)
def test_load_hooks_register_the_real_quantized_providers(model_type, monkeypatch):
    """register_shared_providers (the engine load's registration) is what makes row lockstep share quantized layers:
    if it silently did not register, every quantized layer would decline (correct, but no sharing)."""
    from yunshu_engine.arch import registry
    from yunshu_engine.blocks import linear as shared_linear

    monkeypatch.setattr(shared_linear, "_QUANTIZED_LINEAR", None)
    monkeypatch.setattr(shared_linear, "_QUANTIZED_SUPPORTED", None)
    q = nn.QuantizedLinear(512, 64, bias=False, group_size=64, bits=4)
    q.scales = q.scales.astype(mx.bfloat16)
    q.biases = q.biases.astype(mx.bfloat16)
    x = mx.zeros((1, 1, 512), dtype=mx.bfloat16)
    with pytest.raises(
        RuntimeError
    ):  # nothing registered: fail loud, never a silent decline
        row_lockstep.quantized_eligible(q, x)
    registry.load_hooks(
        {"model_type": model_type} if model_type else None
    ).register_shared_providers()
    before = row_lockstep.STATS["q_declined"]
    assert row_lockstep.quantized_eligible(q, x)
    assert row_lockstep.STATS["q_declined"] == before


def _switch_bank(module_path):
    sl = pytest.importorskip(module_path)
    lin = sl.SwitchLinear(256, 64, 8, bias=False)
    q = lin.to_quantized(group_size=64, bits=4)
    q.scales = q.scales.astype(mx.bfloat16)
    q.biases = q.biases.astype(mx.bfloat16)
    return q


@pytest.mark.parametrize(
    "module_path", ["mlx_lm.models.switch_layers", "mlx_vlm.models.switch_layers"]
)
def test_routed_expert_gathers_of_rows_share_one_call(_installed, module_path):
    q = _switch_bank(module_path)
    xs = [mx.random.normal((1, 1, 1, 1, 256)).astype(mx.bfloat16) for _ in range(3)]
    idx = [
        mx.array([[[i, 3, 5]]], dtype=mx.uint32) for i in range(3)
    ]  # shared expert 3, 5
    ref = [q(x, i) for x, i in zip(xs, idx, strict=True)]
    out = row_lockstep.run_rows(
        [lambda x=x, i=i: q(x, i) for x, i in zip(xs, idx, strict=True)]
    )
    assert row_lockstep.STATS["switch_shared_calls"] == 1
    assert row_lockstep.STATS["switch_rows_shared"] == 3
    for a, b in zip(out, ref, strict=True):
        assert a.shape == b.shape and bool(mx.array_equal(a, b))


def test_a_sorted_or_multi_position_gather_is_not_shared(_installed):
    q = _switch_bank("mlx_lm.models.switch_layers")
    x = mx.random.normal((1, 1, 1, 1, 256)).astype(mx.bfloat16)
    i = mx.array([[[1, 2]]], dtype=mx.uint32)
    row_lockstep.run_rows([lambda: q(x, i, True), lambda: q(x, i, True)])
    x4 = mx.random.normal((2, 1, 1, 1, 256)).astype(mx.bfloat16)
    i4 = mx.array([[[1, 2]], [[3, 4]]], dtype=mx.uint32)
    row_lockstep.run_rows([lambda: q(x4, i4), lambda: q(x4, i4)])
    assert row_lockstep.STATS["switch_shared_calls"] == 0


@pytest.mark.parametrize(
    ("k", "bits", "group"), [(128, 8, 64), (128, 4, 32), (64, 8, 64)]
)
def test_quad_k_rows_share_through_the_registered_hooks(k, bits, group, monkeypatch):
    """STOCK_QUAD_K lifted for row lockstep: a K 64/128 layer (glm5 8-bit g64 K=128) is eligible through the real load-hook
    registration, runs the quad tile (engagement counter), is not counted as declined, and each row equals the one-row call."""
    from yunshu_engine.arch import registry
    from yunshu_engine.blocks import linear as shared_linear
    from yunshu_engine.kernels.omlx import row_exact_qmv as rq

    monkeypatch.setattr(shared_linear, "_QUANTIZED_LINEAR", None)
    monkeypatch.setattr(shared_linear, "_QUANTIZED_SUPPORTED", None)
    registry.load_hooks(None).register_shared_providers()
    lin = nn.Linear(k, 96, bias=False)
    q = nn.QuantizedLinear.from_linear(lin, group_size=group, bits=bits)
    q.set_dtype(mx.bfloat16)
    xs = [mx.random.normal((1, 1, k)).astype(mx.bfloat16) for _ in range(3)]
    ref = [q(x) for x in xs]
    calls = rq.QUAD_STATS["calls"]
    out = row_lockstep.run_rows([lambda x=x: q(x) for x in xs])
    assert rq.QUAD_STATS["calls"] == calls + 1
    assert row_lockstep.STATS["q_declined"] == 0
    assert row_lockstep.STATS["q_rows_shared"] == 3
    for a, b in zip(out, ref, strict=True):
        assert bool(mx.array_equal(a, b))


def _refusal(b, lens, hidden):
    """None when two or more rows share, else the first refusal reason (or single_row)."""
    picks, refused = b._lockstep_rows(lens, hidden)
    if len(picks) >= 2:
        return None
    return next(iter(refused), "single_row")


def _batch(rows=2, **lm_attrs):
    from types import SimpleNamespace

    from yunshu_engine.round_driver.generic import GenericBatch

    b = object.__new__(GenericBatch)
    b.lm = SimpleNamespace(**lm_attrs)
    b.hiddens = []
    b.time_rows = False
    b.rows = [SimpleNamespace(ngram=None, req=None) for _ in range(rows)]
    return b


def test_every_refusal_of_lockstep_has_a_named_reason():
    from types import SimpleNamespace

    assert _refusal(_batch(1), [1], False) == "single_row"
    needy = _batch()
    needy.rows[0].ngram = SimpleNamespace(needs_hidden=True)
    assert _refusal(needy, [1, 1], True) == "hidden_drafter"
    assert _refusal(needy, [1, 1], False) is None  # no hidden wanted this step
    assert _refusal(_batch(), [1, 3], False) == "window_rows"
    assert (
        _refusal(_batch(row_adapters=object()), [1, 1], False) == "row_adapters"
    )
    assert _refusal(_batch(_rope_deltas=None), [1, 1], False) is None  # per-row state is swapped
    assert _refusal(_batch(), [1, 1], False) is None


def test_a_multi_row_round_that_runs_serially_is_counted_with_its_reason(monkeypatch):
    from yunshu_engine import fallbacks

    b = _batch()
    b.rows = []  # the serial loop has no rows to run: only the selection and its count are under test
    fallbacks.reset()
    monkeypatch.setattr(b, "begin_window", lambda *a: None, raising=False)
    with contextlib.suppress(Exception):  # nothing to concatenate
        b._forward_rows([3, 3], mx.zeros((6,), dtype=mx.int32), False)
    assert fallbacks.counts()["generic_rows_serial_window_rows"]["count"] == 1


def test_rope_state_of_each_row_is_in_place_after_a_park(_installed):
    """An mRoPE model keeps its offsets on itself: a row that reads them after a projection parked must see its own."""
    from types import SimpleNamespace

    from yunshu_engine.round_driver.generic import GenericBatch, RowState

    lin = _lin()

    class StateLM:
        _rope_deltas = None

        def __call__(self, tokens, cache=None, rope_deltas=None):
            if rope_deltas is not None:
                self._rope_deltas = rope_deltas
            y = lin(mx.ones((1, 1, 128), dtype=mx.bfloat16) * tokens[:, :1, None].astype(mx.bfloat16))
            seen = self._rope_deltas  # read after the park: another row ran meanwhile
            return SimpleNamespace(logits=y[..., :4] * 0 + seen.astype(y.dtype).reshape(1, 1, 1))

    lm = StateLM()
    rows = []
    for d in (3, 11, 29):
        st = RowState()
        st.rope_deltas = mx.array([[d]])
        rows.append(SimpleNamespace(cache=[], state=st, n=5, ngram=None, req=None))
    b = object.__new__(GenericBatch)
    b.lm, b.rows, b.hiddens, b.time_rows = lm, rows, [], False
    b._open, b._txns = {}, {}
    assert _refusal(b, [1, 1, 1], False) is None
    out = mx.concatenate(b._forward_lockstep([0, 1, 2], [0, 1, 2], mx.array([1, 2, 3])))
    assert out[:, 0].tolist() == [3.0, 11.0, 29.0]
    assert row_lockstep.STATS["shared_calls"] == 1  # the three rows shared the projection
    assert [int(r.state.saved["_rope_deltas"].item()) for r in rows] == [3, 11, 29]


def test_a_window_row_beside_plain_rows_does_not_make_them_serial():
    """Rows are independent (each one's bits equal its one-row call): one speculative window in the round no longer forces
    the plain one-token rows to run one upstream call each."""
    b = _batch(4)
    assert b._lockstep_rows([1, 3, 1, 1], False) == ([0, 2, 3], {"window_rows": 1})
    assert _refusal(b, [1, 3, 1, 1], False) is None  # three rows still share
    assert b._lockstep_rows([1, 3, 2, 1], False) == ([0, 3], {"window_rows": 2})
    assert _refusal(b, [1, 3, 2, 3], False) == "window_rows"  # one plain row left: nothing to share
    b.lm.row_adapters = object()
    assert b._lockstep_rows([1, 1, 1, 1], False) == ([], {"row_adapters": 4})


class _RopeLM:
    """An mRoPE-like model: offsets live on itself, are overwritten by the ``rope_deltas`` kwarg and read after the projection
    parked (another row ran meanwhile). It records what each call saw."""

    _rope_deltas = None
    _position_ids = None

    def __init__(self):
        self.lin = _lin()
        self.seen: list[tuple[object, object]] = []

    def __call__(self, tokens, cache=None, rope_deltas=None):
        if rope_deltas is not None:
            self._rope_deltas = rope_deltas
        n = tokens.shape[1]
        y = self.lin(mx.ones((1, n, 128), dtype=mx.bfloat16) * tokens[:, :1, None].astype(mx.bfloat16))
        delta = self._rope_deltas  # read after the park
        self.seen.append((None if delta is None else int(delta.item()), self._position_ids))
        value = 0.0 if delta is None else float(delta.item())
        return SimpleNamespace(logits=y[..., :4] * 0 + value)


def _rope_batch(lm, states):
    """A GenericBatch over rows whose RowState is ``(rope_deltas kwarg, saved dict)``."""
    from yunshu_engine.round_driver.generic import GenericBatch, RowState

    rows = []
    for deltas, saved in states:
        st = RowState()
        st.rope_deltas = None if deltas is None else mx.array([[deltas]])
        st.saved = {k: (mx.array([[v]]) if isinstance(v, int) else v) for k, v in saved.items()}
        rows.append(SimpleNamespace(cache=[], state=st, n=5, ngram=None, req=None))
    b = object.__new__(GenericBatch)
    b.lm, b.rows, b.hiddens, b.time_rows = lm, rows, [], False
    b.taps, b.row_s = [None] * len(rows), [None] * len(rows)
    b._open, b._txns = {}, {}
    return b


def test_a_window_row_beside_lockstep_rows_reads_its_own_rope_state():
    """The serial row of a round reads the model's attributes too: it must start from its own saved offsets, not from the last
    lockstep row's (a row whose ``rope_deltas`` kwarg is None, e.g. after an APC restore, only has ``saved``)."""
    lm = _RopeLM()
    b = _rope_batch(lm, [(3, {"_rope_deltas": 3}), (None, {"_rope_deltas": 7}), (11, {"_rope_deltas": 11})])
    out = b._forward_rows([1, 2, 1], mx.array([1, 2, 2, 3]), False)
    assert out[:, 0].tolist() == [3.0, 7.0, 7.0, 11.0]  # rows 0, window row 1 (two positions), row 2
    assert row_lockstep.STATS["shared_calls"] >= 1  # rows 0 and 2 still shared
    assert [int(r.state.saved["_rope_deltas"].item()) for r in b.rows] == [3, 7, 11]


def test_the_model_keeps_its_own_rope_state_after_a_lockstep_step():
    lm = _RopeLM()
    lm._rope_deltas, lm._position_ids = mx.array([[99]]), "before"
    b = _rope_batch(lm, [(3, {"_rope_deltas": 3}), (11, {"_rope_deltas": 11})])
    b._forward_lockstep([0, 1], [0, 1], mx.array([1, 2]))
    assert int(lm._rope_deltas.item()) == 99 and lm._position_ids == "before"


def test_a_row_alone_and_the_same_row_beside_others_see_the_same_position_ids():
    """Solo and concurrent must agree: the leftover of an earlier request on the model is never a row's state."""
    leftover = "someone else's 3-D ids"
    solo_lm = _RopeLM()
    solo_lm._position_ids = leftover
    _rope_batch(solo_lm, [(3, {"_rope_deltas": 3})])._forward_rows([1], mx.array([1]), False)
    lm = _RopeLM()
    lm._position_ids = leftover
    b = _rope_batch(lm, [(3, {"_rope_deltas": 3}), (11, {"_rope_deltas": 11})])
    b._forward_rows([1, 1], mx.array([1, 2]), False)
    assert solo_lm.seen == [(3, None)]
    assert lm.seen == [(3, None), (11, None)]


def test_rows_with_empty_saved_state_run_in_lockstep():
    lm = _RopeLM()
    b = _rope_batch(lm, [(None, {}), (None, {}), (5, {})])
    out = b._forward_rows([1, 1, 1], mx.array([1, 2, 3]), False)
    assert out[:, 0].tolist() == [0.0, 0.0, 5.0]
    assert row_lockstep.STATS["shared_calls"] == 1


def test_a_row_that_fails_mid_step_clears_the_run_and_restores_the_model_state():
    class Boom(_RopeLM):
        def __call__(self, tokens, cache=None, rope_deltas=None):
            if int(tokens[0, 0]) == 2:
                self.lin(mx.ones((1, 1, 128), dtype=mx.bfloat16))  # parked once before it fails
                raise RuntimeError("row failed")
            return super().__call__(tokens, cache, rope_deltas)

    lm = Boom()
    lm._rope_deltas = mx.array([[99]])
    b = _rope_batch(lm, [(3, {"_rope_deltas": 3}), (4, {"_rope_deltas": 4}), (11, {"_rope_deltas": 11})])
    with pytest.raises(RuntimeError, match="row failed"):
        b._forward_lockstep([0, 1, 2], [0, 1, 2], mx.array([1, 2, 3]))
    assert row_lockstep._RUN is None
    assert int(lm._rope_deltas.item()) == 99
    ok = _rope_batch(lm, [(3, {"_rope_deltas": 3}), (11, {"_rope_deltas": 11})])
    assert ok._forward_lockstep([0, 1], [0, 1], mx.array([1, 3]))[1][:, 0].tolist() == [11.0]


def test_every_refusal_reason_of_a_mixed_round_is_counted(monkeypatch):
    from yunshu_engine import fallbacks

    lm = _RopeLM()
    b = _rope_batch(lm, [(3, {}), (4, {}), (5, {}), (6, {}), (7, {})])
    b.rows[3].ngram = SimpleNamespace(needs_hidden=False)
    b.time_rows = True  # the drafter row is timed alone
    fallbacks.reset()
    b._forward_rows([1, 1, 2, 1, 1], mx.array([1, 2, 3, 3, 4, 5]), False)
    counts = fallbacks.counts()
    assert counts["generic_rows_serial_window_rows"]["count"] == 1
    assert counts["generic_rows_serial_row_timing"]["count"] == 1


def test_a_lockstep_step_logs_its_engagement_once_for_a_served_run_to_match(caplog):
    import logging

    b = _rope_batch(_RopeLM(), [(3, {"_rope_deltas": 3}), (11, {"_rope_deltas": 11})])
    with caplog.at_level(logging.INFO, logger="yunshu_engine.round_driver.generic"):
        for _ in range(3):
            b._forward_lockstep([0, 1], [0, 1], mx.array([1, 2]))
    lines = [r.getMessage() for r in caplog.records if "lockstep rows engaged" in r.getMessage()]
    assert lines == ["generic layer: lockstep rows engaged (2 rows share projections)"]
