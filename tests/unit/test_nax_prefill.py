"""Fail-closed geometry/version guards for the measured prefill path."""

import json
import os
import subprocess
import sys

import pytest

from tests.support.harness_path import harness_path

pytest.importorskip("mlx.core")
from tests.support.arming_util import arm  # noqa: E402
from tests.support.split_plans import NO_SPLIT
from yunshu_engine import arithmetic_id
from yunshu_engine.kernels import nax_prefill  # noqa: E402


def use_device(
    monkeypatch,
    name="Apple M5 Max",
    architecture="applegpu_g17s",
    mlx="0.32.4",
    os="26.2",
    lib=True,
):
    """Emulate a device for the gates: the synthetic DeviceCaps every module reads."""
    from yunshu_engine.kernels import gpu_probe

    c = gpu_probe.build_caps(
        {"device_name": name, "architecture": architecture},
        os_version=os,
        mlx_version=mlx,
        metallib_nax=lib,
    )
    monkeypatch.setattr(gpu_probe, "caps", lambda: c)


@pytest.mark.parametrize(
    "m,k,n,bits,group,tiled",
    [
        (512, 5120, 17408, 4, 64, True),
        (600, 5120, 17408, 4, 64, True),
        (16384, 5120, 17408, 4, 64, True),
        (2048, 5121, 17408, 4, 64, True),
        (2048, 5120, 48, 5, 64, False),
        (2048, 5120, 248320, 4, 64, True),
        (2048, 5120, 17408, 7, 64, True),  # no 7-bit lane layout
        (2048, 5120, 17408, 4, 32, True),
        (2048, 5120, 17408, 4, 64, False),
    ],
)
def test_unmeasured_shapes_keep_stock(monkeypatch, m, k, n, bits, group, tiled):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    assert not nax_prefill.eligible(m, k, n, bits, group, tiled)


def test_measured_shapes_require_enable(monkeypatch):
    monkeypatch.setattr(nax_prefill, "_enabled", False)
    assert not nax_prefill.eligible(2048, 5120, 17408, 4, 64, True)
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    assert nax_prefill.eligible(2048, 5120, 17408, 4, 64, True)
    assert nax_prefill.eligible(8192, 17408, 5120, 5, 64, True)


def test_old_version_or_bad_abi_disables_even_a_previous_enable(monkeypatch):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    use_device(monkeypatch, mlx="0.32.2")
    assert not nax_prefill.enable()
    assert not nax_prefill.enabled()
    # a newer MLX is tried, and its lane header ABI check decides
    use_device(monkeypatch, mlx="0.33.0")

    def bad_abi():
        raise ValueError("ABI changed")

    monkeypatch.setattr(nax_prefill, "lane_header", bad_abi)
    assert not nax_prefill.enable()


@pytest.mark.parametrize("name", ["Apple M5", "Apple M5 Pro", "Apple M5 Max"])
def test_every_m5_variant_enables(monkeypatch, name):
    """User 2026-11-11: NAX must reach every M5, not only the M5 Max it was measured on."""
    use_device(monkeypatch, name=name)
    monkeypatch.setattr(nax_prefill, "lane_header", lambda: "known ABI")
    assert nax_prefill.enable()
    use_device(monkeypatch, name="Apple M4 Max", architecture="applegpu_g16s")
    assert not nax_prefill.enable()


@pytest.mark.parametrize("version", ["0.32.3", "0.32.4"])
def test_known_device_and_abi_can_enable(monkeypatch, version):
    monkeypatch.setattr(nax_prefill, "_enabled", False)
    use_device(monkeypatch, mlx=version)
    monkeypatch.setattr(nax_prefill, "lane_header", lambda: "known ABI")
    assert nax_prefill.enable()
    assert nax_prefill.enabled()


def test_source_change_changes_arithmetic_namespace(monkeypatch):
    nax_prefill.arithmetic_id.cache_clear()
    monkeypatch.setattr(nax_prefill, "lane_header", lambda: "kernel A")
    first = nax_prefill.arithmetic_id()
    nax_prefill.arithmetic_id.cache_clear()
    monkeypatch.setattr(nax_prefill, "lane_header", lambda: "kernel B")
    assert nax_prefill.arithmetic_id() != first
    nax_prefill.arithmetic_id.cache_clear()


def test_long_narrow_dispatch_does_not_widen_general_row_limit(monkeypatch):
    import mlx.core as mx

    from yunshu_engine.kernels.tensorfold import lane_qmm

    def fake_kernel(name):
        def run(**kwargs):
            return [
                mx.zeros(kwargs["output_shapes"][0], dtype=kwargs["output_dtypes"][0])
            ]

        return run

    monkeypatch.setattr(lane_qmm, "_kernel", fake_kernel)
    monkeypatch.setattr(lane_qmm, "_xs_cache", {})
    x = mx.zeros((1024, 64), dtype=mx.bfloat16)
    weight = mx.zeros((48, 8), dtype=mx.uint32)
    sbt = mx.zeros((1, 48, 2), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="at most"):
        lane_qmm.lane_matmul(x, weight, sbt, row_block=32, row_limit=512)
    got = lane_qmm.lane_matmul(x, weight, sbt, row_block=32, prefill_narrow=True)
    assert got.shape == (1024, 48)
    with pytest.raises(ValueError, match="long narrow"):
        lane_qmm.lane_matmul(
            x,
            mx.zeros((256, 8), dtype=mx.uint32),
            mx.zeros((1, 256, 2), dtype=mx.bfloat16),
            row_block=32,
            prefill_narrow=True,
        )


def test_lane_prefill_native_route_skips_stock_layout(monkeypatch):
    import mlx.core as mx

    from yunshu_engine.blocks import linear as lane_linear

    layer = lane_linear.LaneLinear(
        mx.zeros((256, 8), dtype=mx.uint32),
        mx.zeros((256, 1), dtype=mx.bfloat16),
        mx.zeros((256, 1), dtype=mx.bfloat16),
        4,
        64,
    )
    arm(monkeypatch, stock_rows=512)
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    monkeypatch.setattr(
        layer, "stock", lambda: pytest.fail("native lane loader must not untile")
    )
    calls = []

    def native(x, weight, sbt, *, bits):
        calls.append((weight, sbt, bits))
        return mx.zeros((x.shape[0], 256), dtype=mx.bfloat16)

    monkeypatch.setattr(nax_prefill, "matmul", native)
    result = layer(mx.zeros((1, 1024, 64), dtype=mx.bfloat16))
    assert result.shape == (1, 1024, 256)
    assert calls == [(layer.weight, layer.sbt, 4)]


def test_lane_arithmetic_id_includes_native_source_only_when_stock_enabled(monkeypatch):

    monkeypatch.setattr(nax_prefill, "_enabled", True)
    monkeypatch.setattr(nax_prefill, "arithmetic_id", lambda: "native-source-A")
    arm(monkeypatch, stock_rows=512)
    assert arithmetic_id.linear_id(NO_SPLIT) == "stock-qmm-gt512+native-source-A"
    arm(monkeypatch, stock_rows=0)
    assert arithmetic_id.linear_id(NO_SPLIT) == "lane-qmm"


@pytest.mark.parametrize(
    "architecture", ["applegpu_g16s", "applegpu_g19s", "", "unknown"]
)
def test_unmeasured_generation_cannot_enable(monkeypatch, architecture):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    use_device(monkeypatch, architecture=architecture, mlx="0.32.3")
    monkeypatch.setattr(
        nax_prefill,
        "lane_header",
        lambda: pytest.fail("unsupported GPU must not load NAX headers"),
    )
    assert not nax_prefill.enable()
    assert not nax_prefill.enabled()


@pytest.mark.parametrize("rows", [513, 534, 535, 536, 600, 1023, 2047])
@pytest.mark.parametrize("entry", ["call", "prefill"])
def test_short_tail_native_route_skips_untile(monkeypatch, rows, entry):
    import mlx.core as mx

    from yunshu_engine.blocks import linear as lane_linear

    layer = lane_linear.LaneLinear(
        mx.zeros((256, 8), dtype=mx.uint32),
        mx.zeros((256, 1), dtype=mx.bfloat16),
        mx.zeros((256, 1), dtype=mx.bfloat16),
        4,
        64,
    )
    arm(monkeypatch, stock_rows=512)
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    monkeypatch.setattr(
        layer, "stock", lambda: pytest.fail("short tail must not untile")
    )
    calls = []

    def native(x, weight, sbt, *, bits):
        calls.append(x.shape[0])
        return mx.zeros((x.shape[0], 256), dtype=mx.bfloat16)

    monkeypatch.setattr(nax_prefill, "matmul", native)

    def make(mx, x, weight, scales, biases, *, bits, bm, bn, sbt):
        assert bm == 64 and bn == 64
        return lambda: native(x, weight, sbt, bits=bits)

    monkeypatch.setattr(nax_prefill, "make", make)
    x = mx.zeros((1, rows, 64), dtype=mx.bfloat16)
    got = layer(x) if entry == "call" else layer.prefill([x])[0]
    assert got.shape == (1, rows, 256)
    tile = 64 if 512 < rows < 640 else 128
    assert calls == [((rows + tile - 1) // tile) * tile]


@pytest.mark.parametrize("rows", [1, 128, 512, 2049, 8193])
def test_tail_guard_keeps_lane_rows_and_unqualified_large_tails(monkeypatch, rows):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    assert not nax_prefill.tail_eligible(rows, 5120, 17408, 4, 64, True)


@pytest.mark.parametrize("rows", [1, 2, 31, 63, 64, 65, 512, 8192])
def test_split_prefill_geometry_includes_short_pieces(monkeypatch, rows):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    assert nax_prefill.split_eligible(rows, 5120, 17408, 4, 64, True)
    monkeypatch.setattr(nax_prefill, "_enabled", False)
    assert not nax_prefill.split_eligible(rows, 5120, 17408, 4, 64, True)


@pytest.mark.parametrize("rows", [1, 2, 31, 63, 64, 65, 512])
def test_split_prefill_pads_only_rows_and_crops(monkeypatch, rows):
    import mlx.core as mx

    calls = []

    def make(mx, x, weight, scales, biases, *, bits, bm, bn, sbt):
        calls.append((x.shape, bm, bn, bits))
        return lambda: mx.zeros((x.shape[0], 256), dtype=mx.bfloat16)

    monkeypatch.setattr(nax_prefill, "make", make)
    result = nax_prefill.split_matmul(
        mx.zeros((rows, 64), dtype=mx.bfloat16),
        mx.zeros((256, 8), dtype=mx.uint32),
        mx.zeros((1, 256, 2), dtype=mx.bfloat16),
        bits=4,
    )
    assert result.shape == (rows, 256)
    assert calls == [((((rows + 63) // 64) * 64, 64), 64, 64, 4)]


def test_split_nax_dispatch_does_not_change_decode(monkeypatch):
    import mlx.core as mx

    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.kernels import gdn_prefill

    layer = lane_linear.LaneLinear(
        mx.zeros((256, 8), dtype=mx.uint32),
        mx.zeros((256, 1), dtype=mx.bfloat16),
        mx.zeros((256, 1), dtype=mx.bfloat16),
        4,
        64,
    )
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    calls = []

    def output(x, *args, **kwargs):
        return mx.zeros((x.shape[0], 256), dtype=mx.bfloat16)

    def lane(x, **kwargs):
        calls.append("decode")
        return output(x)

    def prefill(x, *args, **kwargs):
        calls.append("prefill")
        return output(x)

    monkeypatch.setattr(layer, "_rows", lane)
    monkeypatch.setattr(nax_prefill, "split_matmul", prefill)
    x = mx.zeros((1, 1, 64), dtype=mx.bfloat16)
    assert layer(x).shape == (1, 1, 256)
    with gdn_prefill.prefill_scope(True):
        assert layer(x).shape == (1, 1, 256)
    assert layer(x).shape == (1, 1, 256)
    # the first one-row call left a launch plan (7ed0208a3): later one-row calls launch from it and no longer pass through
    # ``_rows``, so the decode after the scope shows as no further call, not as a second "decode"
    assert layer._one is not None
    # a device whose lane kernels are not certified (the hosted runner's paravirtual GPU) has no launch plan: the decode after
    # the scope goes through ``_rows`` again, still without a prefill-path call
    assert calls == ["decode", "prefill"] + (
        [] if layer._one.plan is not None else ["decode"]
    )


@pytest.mark.parametrize("rows", [64, 1024])
def test_split_prefill_preserves_narrow_gate_launch_and_sum_reuse(monkeypatch, rows):
    import mlx.core as mx

    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.kernels import gdn_prefill

    layer = lane_linear.LaneLinear(
        mx.zeros((48, 8), dtype=mx.uint32),
        mx.zeros((48, 1), dtype=mx.bfloat16),
        mx.zeros((48, 1), dtype=mx.bfloat16),
        4,
        64,
    )
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    arm(monkeypatch, sum_reuse=True)
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    calls = []

    def narrow(x, *, prefill_narrow=False, cache_input=None):
        calls.append((x.shape[0], prefill_narrow, cache_input))
        return mx.zeros((x.shape[0], 48), dtype=mx.bfloat16)

    monkeypatch.setattr(layer, "_rows", narrow)
    x = mx.zeros((1, rows, 64), dtype=mx.bfloat16)
    with gdn_prefill.prefill_scope(True):
        assert layer(x).shape == (1, rows, 48)
    assert len(calls) == 1
    assert calls[0][:2] == (rows, rows > 512)
    assert calls[0][2] is (x if rows <= 128 else None)


# MLX reads MLX_ENABLE_INT8_QMM once per process, so each mode is measured in its own child
_LANE_AGAINST_FP32 = """
import json
import mlx.core as mx
from yunshu_engine.kernels import nax_prefill
from yunshu_engine.kernels.tensorfold import lane_qmm

assert nax_prefill.enable()
out = {}
for bits in (2, 3, 4, 5, 6, 8):
    mx.random.seed(bits)
    w = (mx.random.normal((1024, 2560)) * 0.02).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w, group_size=64, bits=bits)
    x = mx.random.normal((1024, 2560)).astype(mx.bfloat16)
    got = nax_prefill.matmul(x, lane_qmm.tile_weight(wq, lane_qmm.NT, 64, bits=bits), lane_qmm.pack_scales(s, b), bits=bits)
    assert nax_prefill.eligible(1024, 2560, 1024, bits, 64, True)
    stock = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=bits)
    # float32 scales and biases: given bf16 ones, dequantize rounds in bf16 even with dtype=float32
    dense = mx.dequantize(wq, s.astype(mx.float32), b.astype(mx.float32), group_size=64, bits=bits, dtype=mx.float32)
    exact = x.astype(mx.float32) @ dense.T
    error = lambda a: mx.abs(a.astype(mx.float32) - exact).mean().item()
    out[bits] = {"lane": error(got), "stock": error(stock), "floor": error(exact.astype(mx.bfloat16)),
                 "equal": mx.array_equal(got, stock).item()}
print(json.dumps(out))
"""


@pytest.mark.m5_gpu
@pytest.mark.parametrize("int8", ["0", "1"], ids=["served", "mlx-default"])
def test_nax_lane_matmul_is_no_further_from_fp32_than_stock(int8):
    """Every lane bit width against fp32 arithmetic on the stored weight, and against stock in both MLX modes.

    ``served`` (MLX_ENABLE_INT8_QMM=0, what the engine runs): the lane and stock ``quantized_matmul`` are as exact as
    each other. ``mlx-default`` (int8 activations on): stock errs about 0.0050 at 4, 6 and 8 bits against the lane's
    0.0017 (M5, mlx 0.33.0.dev20261219), so a comparison made without the switch describes a kernel we do not serve."""
    env = dict(
        os.environ, MLX_ENABLE_INT8_QMM=int8, PYTHONPATH=os.pathsep.join(sys.path)
    )
    child = subprocess.run(
        [sys.executable, "-c", _LANE_AGAINST_FP32],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert child.returncode == 0, child.stderr[-2000:]
    for bits, row in json.loads(child.stdout.strip().splitlines()[-1]).items():
        assert row["lane"] <= 1.02 * row["stock"], (bits, row)
        # no more than a weight rounded to bf16 costs (1.0 to 1.6 times the output rounding)
        assert row["lane"] <= 1.75 * row["floor"], (bits, row)
        if int8 == "0":
            assert row["stock"] <= 1.02 * row["lane"], (bits, row)


def test_an_m5_on_an_old_macos_or_without_nax_kernels_cannot_enable(monkeypatch):
    for kw in ({"os": "26.1"}, {"lib": False}):
        use_device(monkeypatch, **kw)
        monkeypatch.setattr(
            nax_prefill,
            "lane_header",
            lambda: pytest.fail("no NAX: the header must not load"),
        )
        assert not nax_prefill.enable() and not nax_prefill.enabled()


def test_lane_source_matches_main_qmm_abi():
    """MLX main added `typename U` after aligned_N and a `k_end` argument to qmm_t_nax_tgp_impl; the lane call must pass both."""
    # source-scan: the lane's generated Metal source must match MLX main's qmm ABI; compiling it needs the M5 NAX GPU
    import inspect

    src = inspect.getsource(nax_prefill.compiled)
    assert "true, bfloat, {bm}, 64, {bn}, {wm}, {wn}>" in src
    assert "dims[0], dims[1], dims[2], dims[0]," in src


def test_parity_script_dry_run():
    import importlib.util

    path = harness_path("mlxmain_lane_parity.py")
    spec = importlib.util.spec_from_file_location("mlxmain_lane_parity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--dry-run", "--bits", "4"]) == 0
