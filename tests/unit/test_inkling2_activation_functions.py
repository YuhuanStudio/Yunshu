"""Which Metal expression reproduces MLX's sigmoid, tanh and divide bit for bit (the Inkling softcapped SwiGLU kernel must use them)."""

import pytest

mx = pytest.importorskip("mlx.core")


def _gpu() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


_SRC = r"""
    uint i = thread_position_in_grid.x;
    float x = in[i];
    float ax = metal::abs(x);
    float y = 1.0f / (1.0f + metal::exp(-ax));
    s0[i] = x < 0 ? 1.0f - y : y;                        // MLX's abs-trick form, metal::exp
    s1[i] = 1.0f / (1.0f + metal::exp(-x));              // the plain form
    float yp = 1.0f / (1.0f + metal::precise::exp(-ax));
    s2[i] = x < 0 ? 1.0f - yp : yp;                      // abs-trick, precise exp
    s3[i] = 1.0f / (1.0f + metal::precise::exp(-x));
    t0[i] = metal::tanh(x);
    t1[i] = metal::precise::tanh(x);
    t2[i] = metal::fast::tanh(x);
    float yf = 1.0f / (1.0f + metal::fast::exp(-ax));
    s4[i] = x < 0 ? 1.0f - yf : yf;                      // abs-trick, fast exp
    s5[i] = 1.0f / (1.0f + metal::fast::exp(-x));
    float y6 = 1.0f / (1.0f + metal::exp2(-ax * 1.44269504089f));
    s6[i] = x < 0 ? 1.0f - y6 : y6;                      // abs-trick, exp2
    s7[i] = 1.0f / (1.0f + metal::exp2(-x * 1.44269504089f));
    float y8 = metal::fast::divide(1.0f, 1.0f + metal::precise::exp(-ax));
    s8[i] = x < 0 ? 1.0f - y8 : y8;
    s9[i] = 0.5f * metal::precise::tanh(0.5f * x) + 0.5f;
    s10[i] = 1.0f / (1.0f + metal::precise::exp(-x));
    d4[i] = x / 4.0f;
    d25[i] = x / 25.0f;
"""


@pytest.mark.parametrize("math_mode", ["safe", "fast"])
def test_report_which_variants_equal_mlx(math_mode):
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    names = [
        "s0",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
        "s7",
        "s8",
        "s9",
        "s10",
        "t0",
        "t1",
        "t2",
        "d4",
        "d25",
    ]
    kern = mx.fast.metal_kernel(
        name=f"act_probe_{math_mode}",
        input_names=["in"],
        output_names=names,
        source=_SRC,
        compile_options={"math_mode": "safe"} if math_mode == "safe" else {},
    )
    mx.random.seed(3)
    n = 1 << 20
    # gate / up are bf16 values widened to fp32, mostly within a few tens
    x = (mx.random.normal((n,)) * 6.0).astype(mx.bfloat16).astype(mx.float32)
    outs = kern(
        inputs=[x],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n,)] * len(names),
        output_dtypes=[mx.float32] * len(names),
    )
    want = {
        "s0": mx.sigmoid(x),
        "s1": mx.sigmoid(x),
        "s2": mx.sigmoid(x),
        "s3": mx.sigmoid(x),
        **{f"s{k}": mx.sigmoid(x) for k in range(4, 11)},
        "t0": mx.tanh(x),
        "t1": mx.tanh(x),
        "t2": mx.tanh(x),
        "d4": x / 4.0,
        "d25": x / 25.0,
    }
    line = []
    for name, got in zip(names, outs, strict=True):
        mx.eval(got, want[name])
        bad = int((got != want[name]).sum().item())
        line.append(f"{name}:{bad}")
    print(f"ACT-FUNCS {math_mode}: mismatching elements of {n}: " + " ".join(line))
