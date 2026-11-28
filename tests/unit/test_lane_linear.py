"""Row-invariant lane projections (round driver): a row's bits do not depend
on how many rows share the call, including calls cut into 128-row pieces."""

import pytest

from tests.support.arming_util import arm  # noqa: E402
from yunshu_engine.kernels import arming  # noqa: E402

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from tests.support.split_plans import NO_SPLIT
from yunshu_engine import arithmetic_id
from yunshu_engine.blocks import linear as lane_linear  # noqa: E402
from yunshu_engine.kernels.tensorfold.lane_qmm import ready  # noqa: E402

pytestmark = pytest.mark.skipif(
    not ready(),
    reason="lane tensor-op arithmetic self-test failed on this GPU / Metal compiler",
)


@pytest.fixture(autouse=True)
def _lane_everywhere(monkeypatch):
    # STOCK_ROWS is process-global: a Qwen4 lane setup (32) or the 27B prefill mode (512) left by another test sends the
    # 300-row call to MLX's stock matmul, which is not the lane arithmetic this file checks
    arm(monkeypatch, stock_rows=0)


@pytest.mark.parametrize(
    "bits,n",
    [(4, 3072), (5, 3072), (8, 1024), (4, 48), (5, 16), (2, 48), (3, 16), (6, 48)],
)
def test_rows_invariant_to_row_count(bits, n):
    mx.random.seed(1)
    lin = nn.Linear(512, n, bias=False)
    lin.set_dtype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits)
    assert lane_linear.eligible(q)
    lane = lane_linear.LaneLinear.from_quantized(q)
    x = mx.random.normal((300, 512)).astype(mx.bfloat16)
    full = lane(x)
    for m in (1, 2, 5, 16, 33, 128, 129, 300):
        assert mx.array_equal(lane(x[:m]), full[:m]).item(), m
    for i in (0, 77, 250):
        assert mx.array_equal(lane(x[i : i + 1]), full[i : i + 1]).item(), i
    # close to MLX's own quantized matmul (different summation order only)
    ref = q(x).astype(mx.float32)
    assert float(mx.abs(full.astype(mx.float32) - ref).max()) < 0.05


def test_convert_swaps_eligible_layers():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(256, 128, bias=False)
            self.b = nn.Linear(256, 20, bias=False)  # N % 4 == 0
            self.c = nn.Linear(256, 30, bias=False)  # N % 4 != 0: stays

    m = Tiny()
    m.set_dtype(mx.bfloat16)
    nn.quantize(m, group_size=64, bits=4)
    out = lane_linear.convert(m)
    assert out["converted"] == 2
    assert isinstance(m.a, lane_linear.LaneLinear)
    assert isinstance(m.b, lane_linear.LaneLinear)
    assert isinstance(m.c, nn.QuantizedLinear)
    assert out["skipped"] == ["c"]


@pytest.mark.parametrize("n", [3072, 48])
def test_quantized_rows_are_mlx_layout_rows(n):
    from yunshu_engine.draft_vocab import DraftVocab

    mx.random.seed(2)
    lin = nn.Linear(512, n, bias=False)
    lin.set_dtype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    lane = lane_linear.LaneLinear.from_quantized(q)
    ids = mx.array([0, 5, 31, 32, 33, n - 1], dtype=mx.uint32)
    for got, want in zip(
        lane.quantized_rows(ids),
        (q.weight[ids], q.scales[ids], q.biases[ids]),
        strict=True,
    ):
        assert mx.array_equal(got, want).item()
    # the draft vocabulary over a lane head drafts what it drafts over the original
    x = mx.random.normal((3, 512)).astype(mx.bfloat16)
    a, b = DraftVocab(q, n // 2), DraftVocab(lane, n // 2)
    for v in (a, b):
        v.set_context([n // 2 + 1, n - 2] * 10)
    assert mx.array_equal(a.argmax(x), b.argmax(x)).item()


@pytest.mark.parametrize("n", [16, 48, 128])
def test_prefill_of_narrow_projections_is_row_invariant(n):
    """Stock quantized matmul picks its kernel by row count, so a narrow
    projection's prefill goes through the lane kernel: a token's output does
    not depend on the span it prefilled in."""
    mx.random.seed(2)
    lin = nn.Linear(512, n, bias=False)
    lin.set_dtype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    lane = lane_linear.LaneLinear.from_quantized(q)
    x = mx.random.normal((1, 2048, 512)).astype(mx.bfloat16)
    full = lane.prefill([x])[0]
    for m in (37, 100, 512, 1024):
        assert mx.array_equal(lane.prefill([x[:, :m]])[0], full[:, :m]).item(), m


def test_prefill_chunks_run_stock_matmul_only_when_enabled():
    mx.random.seed(4)
    lin = nn.Linear(512, 3072, bias=False)
    lin.set_dtype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    lane = lane_linear.LaneLinear.from_quantized(q)
    x = mx.random.normal((300, 512)).astype(mx.bfloat16)
    lane_out = lane(x)
    assert arming.stock_rows() == 0
    assert arithmetic_id.linear_id(NO_SPLIT) == "lane-qmm"
    arming.set_stock_rows(128)
    try:
        assert arithmetic_id.linear_id(NO_SPLIT) == "stock-qmm-gt128"
        stock_out = lane(x)
        # above the threshold: MLX's own matmul on the same rows
        assert mx.array_equal(stock_out, q(x)).item()
        assert not mx.array_equal(stock_out, lane_out).item()
        # at or below it (decode / verify / short tails): still the lane kernel
        assert mx.array_equal(lane(x[:128]), lane_out[:128]).item()
        assert mx.array_equal(lane(x[:5]), lane_out[:5]).item()
    finally:
        arming.set_stock_rows(0)
    assert mx.array_equal(lane(x), lane_out).item()


def test_wide_prefill_does_not_expand_other_lane_callers_guard():
    from yunshu_engine.kernels.tensorfold import lane_qmm

    assert lane_qmm.MAX_ROWS == 128
    assert lane_linear.PIECE == 512
    x = mx.zeros((129, 512), mx.bfloat16)
    weight = mx.zeros((32, 64), mx.uint32)
    sbt = mx.zeros((8, 32, 2), mx.bfloat16)
    with pytest.raises(ValueError, match="at most 128 rows"):
        lane_qmm.lane_matmul(x, weight, sbt)
    with pytest.raises(ValueError, match="row_limit"):
        lane_qmm.lane_matmul(x, weight, sbt, row_limit=1024)
    actual = lane_qmm.lane_matmul(x, weight, sbt, row_limit=512)
    assert actual.shape == (129, 32)


def test_prefill_narrow_projection_never_takes_the_row_count_dispatch(monkeypatch):
    """The engine turns stock / NAX prefill on for the upstream path; the round
    driver's narrow projections (GDN a / b) must stay on the lane kernel for
    any run length, or a prompt's bits would follow how its atoms were merged."""
    from yunshu_engine.kernels import nax_prefill

    mx.random.seed(5)
    lin = nn.Linear(512, 48, bias=False)
    lin.set_dtype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    lane = lane_linear.LaneLinear.from_quantized(q)
    x = mx.random.normal((1024, 512)).astype(mx.bfloat16)
    ref = lane.prefill([x])[0]
    monkeypatch.setattr(nax_prefill, "narrow_eligible", lambda *a: True)

    def boom(*a):
        raise AssertionError("narrow prefill took the NAX dispatch")

    monkeypatch.setattr(nax_prefill, "record_dispatch", boom)
    arming.set_stock_rows(128)
    try:
        assert mx.array_equal(lane.prefill([x])[0], ref).item()
        assert mx.array_equal(lane.prefill([x[:512]])[0], ref[:512]).item()
    finally:
        arming.set_stock_rows(0)


def test_a_skipped_projection_keeps_verify_windows_narrow():
    # One FP16-scale projection stays a QuantizedLinear (sg8: invariant to 8 rows), so
    # the wide lane windows must not be used even though layer 0 converted.
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen35 import mtp_lane, tree_verify

    def quantized(dtype):
        lin = nn.Linear(512, 64, bias=False)
        lin.set_dtype(mx.bfloat16)
        q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
        q.scales = q.scales.astype(dtype)
        q.biases = q.biases.astype(dtype)
        return q

    class Attn(nn.Module):
        def __init__(self, dtype):
            super().__init__()
            self.q_proj = quantized(dtype)

    class LM(nn.Module):
        def __init__(self, dtypes):
            super().__init__()
            self.layers = [Attn(d) for d in dtypes]

    for dtypes, skipped in (
        ((mx.bfloat16, mx.bfloat16), 0),
        ((mx.bfloat16, mx.float16), 1),
    ):
        lm = LM(dtypes)
        assert lane_linear.convert(lm)["skipped"] == (
            ["layers.1.q_proj"] if skipped else []
        )
        view = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(is_linear=False, self_attn=lm.layers[0])]
            ),
            _yunshu_lane_skipped=lm._yunshu_lane_skipped,
        )
        assert tree_verify.lane_projections(view) is (not skipped)
        if skipped:
            assert mtp_lane.verify_max_rows(True, view) == 8


@pytest.mark.parametrize(
    "bits,n,k", [(5, 5120, 17408), (4, 5120, 17408), (8, 34816, 5120)]
)
def test_measured_projection_rows_match_the_unmodified_wide_path(bits, n, k):
    mx.random.seed(47)
    weight, scales, biases = mx.quantize(
        mx.random.normal((n, k)).astype(mx.bfloat16), bits=bits, group_size=64
    )
    layer = lane_linear.LaneLinear(weight, scales, biases, bits, 64)
    x = mx.random.normal((64, k)).astype(mx.bfloat16)
    expected = layer.lane_only(x)
    mx.eval(expected)
    for rows in range(1, 33):
        assert mx.array_equal(
            layer.lane_only(x[:rows]).view(mx.uint16), expected[:rows].view(mx.uint16)
        ).item(), (
            bits,
            rows,
        )


@pytest.mark.parametrize("bits,n", [(5, 256), (8, 48), (4, 512)])
def test_group_128_is_read_as_two_64_groups(bits, n):
    """A checkpoint's 128-groups run the lane kernel as 64-groups with the scale and bias repeated: the
    dequantized weight is the same, and rows are invariant to the row count."""
    mx.random.seed(2)
    lin = nn.Linear(512, n, bias=False)
    lin.set_dtype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=128, bits=bits)
    assert lane_linear.eligible(q)
    lane = lane_linear.LaneLinear.from_quantized(q)
    assert lane.group_size == 64
    wide = mx.dequantize(q.weight, q.scales, q.biases, group_size=128, bits=bits)
    split = mx.dequantize(
        q.weight,
        mx.repeat(q.scales, 2, axis=1),
        mx.repeat(q.biases, 2, axis=1),
        group_size=64,
        bits=bits,
    )
    assert mx.array_equal(wide, split).item()
    x = mx.random.normal((40, 512)).astype(mx.bfloat16)
    full = lane(x)
    for m in (1, 2, 16, 33):
        assert mx.array_equal(lane(x[:m]), full[:m]).item(), m
    assert float(mx.abs(full.astype(mx.float32) - q(x).astype(mx.float32)).max()) < 0.1


def test_convert_skip_keeps_named_projections():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Linear(256, 128, bias=False)
            self.lm_head = nn.Linear(256, 128, bias=False)

    m = Tiny()
    m.set_dtype(mx.bfloat16)
    nn.quantize(m, group_size=64, bits=4)
    out = lane_linear.convert(m, skip=("lm_head",))
    assert out["converted"] == 1 and isinstance(m.lm_head, nn.QuantizedLinear)
    assert isinstance(m.body, lane_linear.LaneLinear)


def test_convert_frees_replaced_layers_batch_by_batch(monkeypatch):
    """The conversion must not keep every replaced QuantizedLinear alive until it returns: at each
    materialisation the earlier batches' old layers are already gone (it doubled the projections at the
    27B load peak)."""
    import gc
    import weakref

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(12):
                setattr(self, f"l{i}", nn.Linear(512, 256, bias=False))

    m = Stack()
    m.set_dtype(mx.bfloat16)
    nn.quantize(m, group_size=64, bits=4)
    olds = [weakref.ref(getattr(m, f"l{i}")) for i in range(12)]
    alive_at_eval = []
    real_eval = mx.eval

    def spy(*a, **k):
        real_eval(*a, **k)
        gc.collect()
        alive_at_eval.append(sum(r() is not None for r in olds))

    monkeypatch.setattr(lane_linear, "EVAL_BATCH_BYTES", 1)  # one layer per batch
    monkeypatch.setattr(lane_linear.mx, "eval", spy)
    assert lane_linear.convert(m)["converted"] == 12
    # layer k's eval happens with at most the layer being converted still referenced
    assert alive_at_eval and max(alive_at_eval) <= 2, alive_at_eval


def test_a_decode_projection_never_enters_module_getattr(monkeypatch):
    """The hot path reads arrays by item and the per-module defaults (nt, sk) from the class: Module.__getattr__ (a Python call,
    and a raise for a missing name) ran 8 times per projection per decode step before; a per-module override still wins."""
    mx.random.seed(1)
    lin = nn.Linear(512, 3072, bias=False)
    lin.set_dtype(mx.bfloat16)
    lane = lane_linear.LaneLinear.from_quantized(
        nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    )
    x = mx.random.normal((1, 512)).astype(mx.bfloat16)
    want = lane(x)
    mx.eval(want)
    seen: list[str] = []
    orig = nn.Module.__getattr__

    def spy(self, key):
        seen.append(key)
        return orig(self, key)

    monkeypatch.setattr(nn.Module, "__getattr__", spy)
    got = lane(x)
    mx.eval(got)
    monkeypatch.undo()
    assert mx.array_equal(got, want).item()
    assert not seen, seen
    assert lane.nt == lane_linear.lane_qmm.NT and lane.sk is None
    lane.sk = 8
    assert lane.sk == 8 and lane_linear.LaneLinear.sk is None
