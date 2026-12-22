"""Which accumulation reproduces the stock route combine, ``(out.astype(f32) * weights[..., None]).sum(axis=-2).astype(bf16)`` (compiled)."""

import pytest

mx = pytest.importorskip("mlx.core")


def _gpu() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


_SRC = r"""
    #pragma METAL fp contract(off)
    uint c = thread_position_in_grid.x;
    float p[8];
    for (int k = 0; k < 8; ++k) p[k] = float(parts[k * N + c]) * wts[k];   // each product rounded to float
    float s_seq = 0.0f;
    for (int k = 0; k < 8; ++k) s_seq = s_seq + p[k];
    float s_seq1 = p[0];
    for (int k = 1; k < 8; ++k) s_seq1 = s_seq1 + p[k];
    float s_rev = 0.0f;
    for (int k = 7; k >= 0; --k) s_rev = s_rev + p[k];
    float s_pair = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    float s_pair2 = (((p[0] + p[4]) + (p[1] + p[5])) + ((p[2] + p[6]) + (p[3] + p[7])));
    float s_fma = 0.0f;
    for (int k = 0; k < 8; ++k) s_fma = metal::fma(float(parts[k * N + c]), wts[k], s_fma);
    float s_4x2 = (((p[0] + p[1]) + p[2]) + p[3]) + (((p[4] + p[5]) + p[6]) + p[7]);
    o_seq[c] = T(s_seq);
    o_seq1[c] = T(s_seq1);
    o_rev[c] = T(s_rev);
    o_pair[c] = T(s_pair);
    o_pair2[c] = T(s_pair2);
    o_fma[c] = T(s_fma);
    o_4x2[c] = T(s_4x2);
"""


def test_report_which_accumulation_equals_the_stock_combine():
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    names = ["o_seq", "o_seq1", "o_rev", "o_pair", "o_pair2", "o_fma", "o_4x2"]
    kern = mx.fast.metal_kernel(
        name="combine_probe",
        input_names=["parts", "wts"],
        output_names=names,
        source=_SRC,
        compile_options={"math_mode": "safe"},
    )
    from mlx_vlm.models.inkling2.language import _combine_routes

    mx.random.seed(9)
    n = h = 2304
    bad = dict.fromkeys(names, 0)
    total = 0
    for _ in range(40):
        parts = (mx.random.normal((8, h)) * 2.0).astype(mx.bfloat16)
        w = mx.abs(mx.random.normal((8,))) / 4.0
        w = (w / w.sum() * 8.0).astype(mx.float32)
        want = _combine_routes(parts.reshape(1, 1, 8, h), w.reshape(1, 1, 8)).reshape(h)
        outs = kern(
            inputs=[parts, w],
            template=[("T", mx.bfloat16), ("N", h)],
            grid=(n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(h,)] * len(names),
            output_dtypes=[mx.bfloat16] * len(names),
        )
        mx.eval(want, *outs)
        total += h
        for name, got in zip(names, outs, strict=True):
            bad[name] += int((got != want).sum().item())
    print(
        f"COMBINE-ORDER mismatches of {total}: "
        + " ".join(f"{k}:{v}" for k, v in bad.items())
    )
