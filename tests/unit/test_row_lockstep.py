"""Rows in lockstep share one dense projection call; each row's result equals the one-row call, and rows that diverge neither deadlock nor mix."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("greenlet")

from yunshu_engine.kernels import row_lockstep, window_rows  # noqa: E402


def _marked(module):
    """A projection of the language model as the generic layer builds it: flagged and owned per instance (``window_rows.mark``)."""
    window_rows.mark(module)
    return module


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

    def fake(
        w, x, bias=None
    ):  # the GPU kernel is stood in for by the stock matmul per row (CPU)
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


def _lin(
    n=16,
    k=128,
    # K < 16 N: the split-K stock GEMV is not repeated by the row kernel (row_lockstep.supported)
):
    lin = _marked(nn.Linear(k, n, bias=False))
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
    lin = _marked(nn.Linear(128, 16, bias=True))
    lin.weight = lin.weight.astype(mx.bfloat16)
    lin.bias = lin.bias.astype(mx.bfloat16)
    xs = [mx.random.normal((1, 1, 128)).astype(mx.bfloat16) for _ in range(3)]
    out = row_lockstep.run_rows([lambda x=x: lin(x) for x in xs])
    assert _installed == [3]  # the bias rides in the shared call
    assert row_lockstep.STATS["rows_shared"] == 3 and all(
        o.shape == (1, 1, 16) for o in out
    )


def test_a_float_bias_that_is_not_bf16_is_not_shared(_installed):
    lin = _marked(nn.Linear(128, 16, bias=True))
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


def test_time_rows_charges_each_drafting_row_its_share_of_the_shared_round():
    """The driver's per-row timing (cost of a drafter row's window) no longer takes a row out of the lockstep: the round is one
    shared computation, evaluated once, and each drafting row is charged its window positions' share of it."""
    lm = _RopeLM()
    b = _rope_batch(lm, [(3, {}), (4, {}), (5, {})])
    b.rows[1].ngram = SimpleNamespace(needs_hidden=False)
    b.time_rows = True
    out = b._forward_rows([1, 2, 1], mx.array([1, 2, 2, 3]), False)
    assert out.shape[0] == 4
    assert b.row_s[0] is None and b.row_s[2] is None and b.row_s[1] > 0


def test_quantized_rows_park_and_share_one_call(_installed, monkeypatch):
    shared: list[int] = []

    def fake_q(
        module, xs
    ):  # the GPU row-exact qmv is stood in for by the stock call per row
        shared.append(int(xs.shape[0]))
        return mx.concatenate([module(xs[i : i + 1]) for i in range(xs.shape[0])])

    monkeypatch.setattr(row_lockstep, "_quantized_rows", fake_q)
    q = _marked(nn.QuantizedLinear(256, 64, bias=False, group_size=64, bits=4))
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
    q = _marked(
        nn.QuantizedLinear(256, 64, bias=False, group_size=64, bits=2)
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
    q = _marked(nn.QuantizedLinear(k, 64, bias=False, group_size=group, bits=bits))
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
    q = _marked(nn.QuantizedLinear(512, 64, bias=False, group_size=64, bits=4))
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
    return _marked(q)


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
    lin = _marked(nn.Linear(k, 96, bias=False))
    q = _marked(nn.QuantizedLinear.from_linear(lin, group_size=group, bits=bits))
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


def _batch(rows=2, **lm_attrs):
    from types import SimpleNamespace

    from yunshu_engine.round_driver.generic import GenericBatch

    b = object.__new__(GenericBatch)
    b.lm = SimpleNamespace(**lm_attrs)
    b.hiddens = []
    b.time_rows = False
    b.rows = [SimpleNamespace(ngram=None, req=None) for _ in range(rows)]
    return b


def test_no_row_is_refused_the_lockstep():
    """Hidden-state drafters, drafter taps, windows of any length, LoRA adapters and row timing all run in lockstep: no
    ``generic_rows_serial_*`` reason exists any more, and a lone row is a lockstep of one."""
    from yunshu_engine import fallbacks
    from yunshu_engine.round_driver import generic

    assert not hasattr(generic.GenericBatch, "_row_refusal")
    assert not hasattr(generic.GenericBatch, "_lockstep_rows")
    fallbacks.reset()
    lm = _RopeLM()
    b = _rope_batch(lm, [(3, {}), (4, {}), (5, {})])
    b._forward_rows([1, 3, 2], mx.array([1, 2, 2, 2, 3, 3]), False)
    assert not [k for k in fallbacks.counts() if k.startswith("generic_rows_serial")]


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
            y = lin(
                mx.ones((1, 1, 128), dtype=mx.bfloat16)
                * tokens[:, :1, None].astype(mx.bfloat16)
            )
            seen = self._rope_deltas  # read after the park: another row ran meanwhile
            return SimpleNamespace(
                logits=y[..., :4] * 0 + seen.astype(y.dtype).reshape(1, 1, 1)
            )

    lm = StateLM()
    rows = []
    for d in (3, 11, 29):
        st = RowState()
        st.rope_deltas = mx.array([[d]])
        rows.append(SimpleNamespace(cache=[], state=st, n=5, ngram=None, req=None))
    b = object.__new__(GenericBatch)
    b.lm, b.rows, b.hiddens, b.time_rows = lm, rows, [], False
    out = mx.concatenate(b._forward_lockstep([0, 1, 2], [0, 1, 2], mx.array([1, 2, 3])))
    assert out[:, 0].tolist() == [3.0, 11.0, 29.0]
    assert (
        row_lockstep.STATS["shared_calls"] == 1
    )  # the three rows shared the projection
    assert [int(r.state.saved["_rope_deltas"].item()) for r in rows] == [3, 11, 29]


def test_window_rows_beside_plain_rows_all_run_in_lockstep():
    """Rows are independent (each position's bits equal its one-row call): speculative windows of any length share the round
    with the plain one-token rows instead of running one upstream call each (the ``window_rows`` refusal is gone)."""
    lm = _RopeLM()
    b = _rope_batch(lm, [(3, {}), (4, {}), (5, {}), (6, {})])
    out = b._forward_rows([1, 3, 2, 3], mx.array([1, 2, 2, 2, 3, 3, 4, 4, 4]), False)
    assert out.shape[0] == 9
    assert (
        row_lockstep.STATS["shared_calls"] >= 1
        and row_lockstep.STATS["window_positions"] >= 1
    )


class _RopeLM:
    """An mRoPE-like model: offsets live on itself, are overwritten by the ``rope_deltas`` kwarg and read after the projection
    parked (another row ran meanwhile). It records what each call saw."""

    _rope_deltas = None
    _position_ids = None

    def __init__(self):
        self.lin = _lin()
        setattr(
            self.lin, window_rows._MARK, True
        )  # marked: a window's positions take the window route
        self.seen: list[tuple[object, object]] = []

    def __call__(self, tokens, cache=None, rope_deltas=None):
        if rope_deltas is not None:
            self._rope_deltas = rope_deltas
        n = tokens.shape[1]
        y = self.lin(
            mx.ones((1, n, 128), dtype=mx.bfloat16)
            * tokens[:, :1, None].astype(mx.bfloat16)
        )
        delta = self._rope_deltas  # read after the park
        self.seen.append(
            (None if delta is None else int(delta.item()), self._position_ids)
        )
        value = 0.0 if delta is None else float(delta.item())
        return SimpleNamespace(logits=y[..., :4] * 0 + value)


def _rope_batch(lm, states):
    """A GenericBatch over rows whose RowState is ``(rope_deltas kwarg, saved dict)``."""
    from yunshu_engine.round_driver.generic import GenericBatch, RowState

    rows = []
    for deltas, saved in states:
        st = RowState()
        st.rope_deltas = None if deltas is None else mx.array([[deltas]])
        st.saved = {
            k: (mx.array([[v]]) if isinstance(v, int) else v) for k, v in saved.items()
        }
        rows.append(SimpleNamespace(cache=[], state=st, n=5, ngram=None, req=None))
    b = object.__new__(GenericBatch)
    b.lm, b.rows, b.hiddens, b.time_rows = lm, rows, [], False
    b.taps, b.row_s = [None] * len(rows), [None] * len(rows)
    return b


def test_a_window_row_beside_lockstep_rows_reads_its_own_rope_state():
    """The serial row of a round reads the model's attributes too: it must start from its own saved offsets, not from the last
    lockstep row's (a row whose ``rope_deltas`` kwarg is None, e.g. after an APC restore, only has ``saved``)."""
    lm = _RopeLM()
    b = _rope_batch(
        lm,
        [
            (3, {"_rope_deltas": 3}),
            (None, {"_rope_deltas": 7}),
            (11, {"_rope_deltas": 11}),
        ],
    )
    out = b._forward_rows([1, 2, 1], mx.array([1, 2, 2, 3]), False)
    assert out[:, 0].tolist() == [
        3.0,
        7.0,
        7.0,
        11.0,
    ]  # rows 0, window row 1 (two positions), row 2
    assert (
        row_lockstep.STATS["shared_calls"] >= 1
    )  # all three rows share, the window row with its two positions
    assert row_lockstep.STATS["window_positions"] >= 1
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
    _rope_batch(solo_lm, [(3, {"_rope_deltas": 3})])._forward_rows(
        [1], mx.array([1]), False
    )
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
                self.lin(
                    mx.ones((1, 1, 128), dtype=mx.bfloat16)
                )  # parked once before it fails
                raise RuntimeError("row failed")
            return super().__call__(tokens, cache, rope_deltas)

    lm = Boom()
    lm._rope_deltas = mx.array([[99]])
    b = _rope_batch(
        lm,
        [
            (3, {"_rope_deltas": 3}),
            (4, {"_rope_deltas": 4}),
            (11, {"_rope_deltas": 11}),
        ],
    )
    with pytest.raises(RuntimeError, match="row failed"):
        b._forward_lockstep([0, 1, 2], [0, 1, 2], mx.array([1, 2, 3]))
    assert row_lockstep._RUN is None
    assert int(lm._rope_deltas.item()) == 99
    ok = _rope_batch(lm, [(3, {"_rope_deltas": 3}), (11, {"_rope_deltas": 11})])
    assert ok._forward_lockstep([0, 1], [0, 1], mx.array([1, 3]))[1][:, 0].tolist() == [
        11.0
    ]


class _AdapterLM(_RopeLM):
    """Reads the bank's selected adapter after its projection parked, as ``RowLoRALinear`` reads it after ``base(x)``."""

    def __init__(self, bank):
        super().__init__()
        self.row_adapters = bank
        self.chosen: list = []

    def __call__(self, tokens, cache=None, rope_deltas=None):
        out = super().__call__(tokens, cache, rope_deltas)
        self.chosen.append((int(tokens[0, 0]), self.row_adapters.current))
        return out


def test_rows_with_different_adapters_share_the_round_and_each_sees_its_own_adapter():
    """Per-request LoRA rows are no longer a serial round: the base projection is shared, and the bank selects each row's
    adapter whenever that row runs (``RowLoRALinear`` adds the delta after the park)."""
    from yunshu_engine.round_driver.lora import RowLoRABank

    bank = RowLoRABank(model=None, max_loras=4)
    lm = _AdapterLM(bank)
    b = _rope_batch(lm, [(3, {}), (4, {}), (5, {})])
    for row, adapter in zip(b.rows, ["a", None, "b"], strict=True):
        row.req = SimpleNamespace(adapter=adapter)
    b._forward_rows([1, 1, 1], mx.array([1, 2, 3]), False)
    assert dict(lm.chosen) == {1: "a", 2: None, 3: "b"}
    assert bank.current is None  # the bank is left as the round found it
    assert row_lockstep.STATS["shared_calls"] >= 1


def test_a_lockstep_step_logs_its_engagement_once_for_a_served_run_to_match(caplog):
    import logging

    b = _rope_batch(_RopeLM(), [(3, {"_rope_deltas": 3}), (11, {"_rope_deltas": 11})])
    with caplog.at_level(logging.INFO, logger="yunshu_engine.round_driver.generic"):
        for _ in range(3):
            b._forward_lockstep([0, 1], [0, 1], mx.array([1, 2]))
    lines = [
        r.getMessage()
        for r in caplog.records
        if "lockstep rows engaged" in r.getMessage()
    ]
    assert lines == ["generic layer: lockstep rows engaged (2 rows share projections)"]


class _TapLM(_RopeLM):
    """A model whose call can return the last hidden (``return_hidden``) or layer taps (``capture_layer_ids``)."""

    def __call__(
        self,
        tokens,
        cache=None,
        rope_deltas=None,
        return_hidden=False,
        capture_layer_ids=None,
    ):
        out = super().__call__(tokens, cache, rope_deltas)
        if return_hidden or capture_layer_ids:
            out.hidden_states = [tokens[..., None].astype(mx.float32) * 2]
        return out

    def speculative_draft_hidden(self, h):
        return h + 1


def test_hidden_state_and_tap_rows_run_in_lockstep_and_read_their_own_output():
    """Rows with a hidden-state drafter or layer taps park at the shared projections like plain rows, and each one's hidden / tap
    rows are those of its own call (they were refused as hidden_drafter / drafter_taps and ran one upstream call after another)."""
    from yunshu_engine.round_driver import generic

    lm = _TapLM()
    b = _rope_batch(lm, [(3, {}), (4, {}), (5, {})])
    b.rows[0].ngram = SimpleNamespace(needs_hidden=True)
    b.rows[1].ngram = SimpleNamespace(needs_hidden=False, taps=[2], tap_full=False)
    b.want_hidden = True
    b.hiddens = [None] * 3
    b.taps = [None] * 3
    b.row_s = [None] * 3
    out = b._forward_rows([1, 1, 1], mx.array([1, 2, 3]), True)
    assert out.shape[0] == 3
    assert (
        float(b.hiddens[0][0, 0, 0]) == 1 * 2 + 1
    )  # row 0's own token, through the drafter's hidden
    assert b.taps[1] is not None and float(b.taps[1][0, 0]) == 2 * 2
    assert b.hiddens[1] is None and b.taps[2] is None
    assert row_lockstep.STATS["shared_calls"] > 0
    assert generic.tap_kwargs(b.rows[2]) == {}


def test_window_positions_through_a_shared_projection_equal_the_one_row_calls(
    _installed,
):
    """Two rows parked at one dense projection, one with a 3-position window: each position of the shared call equals the
    stock one-row call of that position (the contract the serial window path computes per position), and the positions of
    all rows travel in one call."""
    lin = _lin()
    setattr(
        lin, window_rows._MARK, True
    )  # a marked language-model projection: the window route applies
    xs = [
        mx.random.normal((1, 3, 128)).astype(mx.bfloat16),
        mx.random.normal((1, 1, 128)).astype(mx.bfloat16),
    ]

    def row(x):
        def run():
            with window_rows.window_if(int(x.shape[1])):
                return lin(x)

        return run

    out = row_lockstep.run_rows([row(x) for x in xs])
    for x, y in zip(xs, out, strict=True):
        ref = mx.concatenate(
            [x[:, i : i + 1] @ lin.weight.T for i in range(x.shape[1])], axis=1
        )
        assert y.shape == ref.shape and bool(mx.array_equal(y, ref))
    assert _installed[0] == 4  # 3 + 1 positions in one shared call
    assert row_lockstep.STATS["window_positions"] == 2


def test_a_park_carries_its_position_count_and_the_window_route_is_asked_only_for_a_window():
    """Per-step host work: the positions of a parked input are counted once (at the park) and the window route is not evaluated for a
    decode row's one position (profile of the 4-row Gemma-4 step: positions_of 656k calls and routed 225k calls per 160 steps)."""

    from yunshu_engine.kernels import row_lockstep as rl

    class Run:
        parked_with: list = []

        def owns(self):
            return True

        def park(self, module, weight, x, n):
            self.parked_with.append(n)
            return "parked"

    linear = _marked(nn.Linear(256, 256, bias=False))
    linear.weight = linear.weight.astype(mx.bfloat16)
    asked = []

    def window():
        asked.append(1)
        return True

    old, rl._RUN = rl._RUN, Run()
    try:
        one = mx.zeros((1, 256), dtype=mx.bfloat16)
        assert rl.intercept(linear, linear.weight, one, window) == "parked"
        assert asked == []  # one position: the route is not asked
        two = mx.zeros((2, 256), dtype=mx.bfloat16)
        assert rl.intercept(linear, linear.weight, two, window) == "parked"
        assert asked == [1] and Run.parked_with == [1, 2]
    finally:
        rl._RUN = old


@pytest.mark.parametrize(
    "shape,expected",
    [
        ((256,), 1),
        ((1, 256), 1),
        ((3, 256), 3),
        ((1, 1, 256), 1),
        ((1, 4, 256), 4),
        ((4, 1, 256), 4),
        ((2, 3, 256), 0),
        ((1, 1, 2, 256), 2),
        ((2, 2, 1, 256), 0),
    ],
)
def test_positions_of_fast_path_equals_the_general_rule(shape, expected):
    """The shapes of a decode row's input take a shortcut (no list per projection call, 220k calls per 160 four-row steps); every shape
    gives what the general rule gives: the product of the leading dims, 0 when more than one is not 1."""
    x = mx.zeros(shape, dtype=mx.bfloat16)
    lead = [d for d in shape[:-1] if d != 1]
    general = 0 if len(lead) > 1 else int(__import__("math").prod(shape[:-1]))
    assert row_lockstep.positions_of(x) == expected == general


def test_a_row_that_fails_while_unwinding_leaves_no_other_row_alive():
    greenlet = pytest.importorskip("greenlet")
    closed = []

    def parks(name, fails):
        def run():
            try:
                greenlet.getcurrent().parent.switch((name, None, None, 0))
            finally:
                closed.append(name)
                if fails:
                    raise RuntimeError("cleanup of " + name)

        return run

    def breaks():
        raise ValueError("the step failed")

    with pytest.raises(ValueError, match="the step failed"):
        row_lockstep.run_rows([parks("a", True), parks("b", False), breaks])
    assert closed == ["a", "b"]  # both, now, and the step's own error came out
