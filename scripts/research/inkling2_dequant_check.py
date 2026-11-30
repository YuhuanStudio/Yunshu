"""Does the installed MLX dequantize Inkling-2-Mini's two expert formats the way the safetensors bytes say?

    python scripts/research/inkling2_dequant_check.py SLICES.safetensors

SLICES holds 64 rows of expert 0 of a layer-0 (NVFP4: U8 packed e2m1 + F8_E4M3 block scales per 16) and a layer-20 (MXFP8: F8_E4M3
elements + U8 e8m0 scales per 32) w13_weight, cut from the checkpoint. A numpy reference decodes the bytes; mx.dequantize(mode=...) decodes
the same bytes; the two must be equal. CPU device unless a second argument "gpu" is given (then mx.dequantize runs on the default Metal device). Prints one line per format and exits 1 on a mismatch."""

import json
import os
import struct
import sys

import numpy as np

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def e4m3(b):
    b = b.astype(np.int32)
    sign = np.where(b & 0x80, -1.0, 1.0)
    exp, man = (b >> 3) & 15, b & 7
    val = np.where(
        exp == 0, man / 8 * 2.0**-6, (1 + man / 8) * 2.0 ** (exp.astype(np.float64) - 7)
    )
    return (sign * val).astype(np.float32)


def load(path):
    raw = open(os.path.expandvars(path), "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + n])
    out = {}
    for k, v in header.items():
        b, e = v["data_offsets"]
        dt = {"U8": np.uint8, "F8_E4M3": np.uint8, "F32": np.float32}[v["dtype"]]
        out[k] = np.frombuffer(raw[8 + n + b : 8 + n + e], dtype=dt).reshape(v["shape"])
    return out


def main(path):
    import mlx.core as mx

    if len(sys.argv) < 3 or sys.argv[2] != "gpu":
        mx.set_default_device(mx.cpu)
    print("device", mx.default_device(), "mlx", mx.__version__)
    t = load(path)
    bad = 0
    # NVFP4: low nibble is the even element, e2m1 sign in bit 3, one e4m3 scale per 16
    w, s = t["L0.w13_weight"][0], t["L0.w13_weight_scale"][0]
    nib = np.stack([w & 15, w >> 4], axis=-1).reshape(w.shape[0], -1)
    ref = (np.where(nib & 8, -1.0, 1.0) * E2M1[nib & 7]).reshape(
        w.shape[0], -1, 16
    ) * e4m3(s)[:, :, None]
    ref = ref.reshape(w.shape[0], -1)
    got = np.array(
        mx.dequantize(
            mx.array(np.ascontiguousarray(w)).view(mx.uint32),
            mx.array(s),
            group_size=16,
            bits=4,
            mode="nvfp4",
        ).astype(mx.float32)
    )
    d = float(np.abs(got - ref).max())
    print(
        f"nvfp4: shape {got.shape} max|mlx - numpy| {d:.3g} ref std {ref.std():.4g} amax[0] {t['L0.amax'][0]:.4g} denom {t['L0.denom'][0]:.4g}"
    )
    bad += d != 0
    # MXFP8: e4m3 elements, one e8m0 scale (2**(b-127)) per 32
    w, s = t["L20.w13_weight"][0], t["L20.w13_weight_scale"][0]
    ref = (
        e4m3(w).reshape(w.shape[0], -1, 32)
        * (2.0 ** (s.astype(np.float32) - 127))[:, :, None]
    ).reshape(w.shape[0], -1)
    got = np.array(
        mx.dequantize(
            mx.array(np.ascontiguousarray(w)).view(mx.uint32),
            mx.array(s),
            group_size=32,
            bits=8,
            mode="mxfp8",
        ).astype(mx.float32)
    )
    d = float(np.abs(got - ref).max())
    print(f"mxfp8: shape {got.shape} max|mlx - numpy| {d:.3g} ref std {ref.std():.4g}")
    bad += d != 0
    print("DEQUANT", "MISMATCH" if bad else "EQUAL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
