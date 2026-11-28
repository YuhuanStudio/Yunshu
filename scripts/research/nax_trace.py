"""Which Metal kernels MLX dispatches for the large matmul-class ops of the served models, at prefill and decode row counts.

Run through gpuq with the metalrt interposer inserted:

    env DYLD_INSERT_LIBRARIES=<metalrt-dir>/libmetalrt_trace2.dylib python nax_trace.py --out trace.json

Each probe builds the op with the real shape, bit width and dtype of a served projection (weights are random: MLX's kernel choice depends on shape,
dtype and quantization, not on values), runs it once to warm, then once under ``metalrt_cap_begin`` / ``metalrt_cap_end``; ``metalrt_profile`` names
the pipeline state of every captured dispatch. A kernel whose name contains "nax" runs on the M5's matrix units.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

LIB = str(host.METALRT / "libmetalrt_trace2.dylib")


def is_nax(name: str) -> bool:
    return "nax" in name.lower()


def summarize(profile: dict) -> dict:
    """{'kernels': [(name, count)], 'nax_dispatches': n, 'other_dispatches': n} of one ``metalrt_profile`` document."""
    rows = [(t["name"], int(t["count"])) for t in profile.get("top", [])]
    nax = sum(c for n, c in rows if is_nax(n))
    return {
        "kernels": rows,
        "nax_dispatches": nax,
        "other_dispatches": sum(c for _, c in rows) - nax,
    }


def verdict(
    summary: dict,
    matmul_markers: tuple[str, ...] = (
        "qmm",
        "qmv",
        "gemm",
        "steel",
        "attention",
        "sdpa",
        "gather",
        "conv",
        "gated_delta",
    ),
) -> str:
    """'nax' when a matrix-class kernel of the op is a NAX one, 'non-nax' when matrix-class kernels ran and none was NAX, else 'unknown'."""
    matrix = [
        n for n, _ in summary["kernels"] if any(m in n.lower() for m in matmul_markers)
    ]
    if not matrix:
        return "unknown"
    return "nax" if any(is_nax(n) for n in matrix) else "non-nax"


def probes(mx, nn):
    """(label, rows, builder): builder() returns a zero-argument callable running the op."""
    bf = mx.bfloat16
    out = []

    def qmm(n, k, bits, group, m, scales=None):
        def build():
            w = mx.random.normal((n, k)).astype(bf)
            wq, s, b = mx.quantize(w, group_size=group, bits=bits)
            if scales is not None:
                s, b = s.astype(scales), b.astype(scales)
            x = mx.random.normal((m, k)).astype(
                scales or bf
            )  # a float16 checkpoint runs float16 activations
            mx.eval(wq, s, b, x)
            return lambda: mx.quantized_matmul(
                x, wq, s, b, transpose=True, group_size=group, bits=bits
            )

        build.flops = 2.0 * m * n * k
        return build

    def gemm(n, k, m):
        def build():
            w = mx.random.normal((n, k)).astype(bf)
            x = mx.random.normal((m, k)).astype(bf)
            mx.eval(w, x)
            return lambda: x @ w.T

        build.flops = 2.0 * m * n * k
        return build

    def gather(e, n, k, bits, tokens, topk):
        def build():
            w = mx.random.normal((e, n, k)).astype(bf)
            wq, s, b = mx.quantize(w, group_size=64, bits=bits)
            rows = tokens * topk
            idx = mx.sort(mx.random.randint(0, e, (rows,)).astype(mx.uint32))
            x = mx.random.normal((rows, 1, k)).astype(bf)
            mx.eval(wq, s, b, idx, x)
            return lambda: mx.gather_qmm(
                x,
                wq,
                s,
                b,
                rhs_indices=idx,
                transpose=True,
                group_size=64,
                bits=bits,
                sorted_indices=True,
            )

        build.flops = 2.0 * tokens * topk * n * k
        return build

    def gather_unsorted(e, n, k, bits, tokens, topk):
        def build():
            w = mx.random.normal((e, n, k)).astype(bf)
            wq, s, b = mx.quantize(w, group_size=64, bits=bits)
            idx = mx.random.randint(0, e, (tokens, topk)).astype(mx.uint32)
            x = mx.random.normal((tokens, 1, 1, k)).astype(bf)
            mx.eval(wq, s, b, idx, x)
            return lambda: mx.gather_qmm(
                x, wq, s, b, rhs_indices=idx, transpose=True, group_size=64, bits=bits
            )

        build.flops = 2.0 * tokens * topk * n * k
        return build

    def sdpa(h, hkv, length, d, causal, q_len=None):
        def build():
            ql = q_len or length
            q = mx.random.normal((1, h, ql, d)).astype(bf)
            k = mx.random.normal((1, hkv, length, d)).astype(bf)
            v = mx.random.normal((1, hkv, length, d)).astype(bf)
            mx.eval(q, k, v)
            return lambda: mx.fast.scaled_dot_product_attention(
                q, k, v, scale=d**-0.5, mask="causal" if causal else None
            )

        build.flops = (
            4.0 * h * (q_len or length) * length * d * (0.5 if causal else 1.0)
        )
        return build

    def depthwise_conv(channels, length, ksize):
        def build():
            x = mx.random.normal((1, length + ksize - 1, channels)).astype(bf)
            w = mx.random.normal((channels, ksize, 1)).astype(bf)
            mx.eval(x, w)
            return lambda: mx.conv1d(x, w, groups=channels)

        return build

    # 27B packed (qwen3_5 dense, oQ4e): the shapes the lane / NAX atoms serve, as stock MLX would run them (the MTP head's are the same)
    for m in (1, 8, 64, 512, 2048):
        out.append(("27b q/k/v-class 4-bit 12288x5120", m, qmm(12288, 5120, 4, 64, m)))
    for m in (2048,):
        out.append(("27b gate/up 4-bit 17408x5120", m, qmm(17408, 5120, 4, 64, m)))
        out.append(("27b down 5-bit 5120x17408", m, qmm(5120, 17408, 5, 64, m)))
        out.append(
            ("27b GDN in_proj_a 5-bit 48x5120 (N<256)", m, qmm(48, 5120, 5, 64, m))
        )
        out.append(("27b lm_head 4-bit 248320x5120", m, qmm(248320, 5120, 4, 64, m)))
    out.append(("27b lm_head 4-bit 248320x5120", 1, qmm(248320, 5120, 4, 64, 1)))
    # Flash-Next oQ2.5e: dense 8-bit, hyper-connection 2/8-bit, shared expert 8-bit, routed experts 2/3-bit (512 experts, top-10)
    for m in (64, 2048):
        out.append(("fn attention 8-bit 12288x2560", m, qmm(12288, 2560, 8, 64, m)))
        out.append(
            ("fn hyper-connection 2-bit 320x10240", m, qmm(320, 10240, 2, 64, m))
        )
        out.append(
            ("fn hyper-connection 8-bit 320x10240", m, qmm(320, 10240, 8, 64, m))
        )
        out.append(("fn shared expert 8-bit 640x2560", m, qmm(640, 2560, 8, 64, m)))
    for bits in (2, 3):
        out.append(
            (
                f"fn routed experts gate/up {bits}-bit E512 640x2560, 2048 tokens x top-10 (sorted)",
                2048,
                gather(512, 640, 2560, bits, 2048, 10),
            )
        )
        out.append(
            (
                f"fn routed experts down {bits}-bit E512 2560x640, 2048 tokens x top-10 (sorted)",
                2048,
                gather(512, 2560, 640, bits, 2048, 10),
            )
        )
        out.append(
            (
                f"fn routed experts {bits}-bit, 4 tokens x top-10 (decode, unsorted)",
                4,
                gather_unsorted(512, 640, 2560, bits, 4, 10),
            )
        )
    # dense mlx-lm 4-bit (Qwen2.5-7B): f16 scales (the checkpoint's) and bf16 scales
    for sc, label in ((mx.float16, "f16"), (bf, "bf16")):
        out.append(
            (
                f"dense 7B 4-bit gate 18944x3584, {label} scales",
                2048,
                qmm(18944, 3584, 4, 64, 2048, scales=sc),
            )
        )
        out.append(
            (
                f"dense 7B 4-bit q 3584x3584, {label} scales",
                2048,
                qmm(3584, 3584, 4, 64, 2048, scales=sc),
            )
        )
    # bf16 float GEMMs: gemma-4 (generic), the DFlash2 drafters, the vision tower
    out.append(("gemma-4 gate/up bf16 10240x2560", 2048, gemm(10240, 2560, 2048)))
    out.append(("gemma-4 q bf16 2048x2560", 2048, gemm(2048, 2560, 2048)))
    out.append(
        (
            "dflash2-27b gate/up bf16 17408x5120 (ring append)",
            2048,
            gemm(17408, 5120, 2048),
        )
    )
    out.append(
        ("dflash2-27b fc bf16 5120x25600 (ring append)", 2048, gemm(5120, 25600, 2048))
    )
    out.append(("dflash2-27b q bf16 4096x5120, 8 rows (draft)", 8, gemm(4096, 5120, 8)))
    out.append(
        ("vision qkv bf16 3456x1152, 4096 patches", 4096, gemm(3456, 1152, 4096))
    )
    out.append(
        ("vision fc1 bf16 4304x1152, 4096 patches", 4096, gemm(4304, 1152, 4096))
    )
    # attention prefill
    out.append(
        ("27b full attention D=256 H24/KV4 causal", 2048, sdpa(24, 4, 2048, 256, True))
    )
    out.append(
        ("27b full attention D=256 H24/KV4 causal", 8192, sdpa(24, 4, 8192, 256, True))
    )
    out.append(
        ("fn full attention D=256 H24/KV2 causal", 2048, sdpa(24, 2, 2048, 256, True))
    )
    out.append(
        (
            "gemma-4 sliding attention D=256 H8/KV2 causal",
            2048,
            sdpa(8, 2, 2048, 256, True),
        )
    )
    out.append(
        (
            "gemma-4 global attention D=512 H8/KV2 causal",
            2048,
            sdpa(8, 2, 2048, 512, True),
        )
    )
    out.append(
        (
            "vision ViT attention D=72 H16 bidirectional",
            4096,
            sdpa(16, 16, 4096, 72, False),
        )
    )
    out.append(
        ("27b GDN depthwise conv1d 10240ch k4", 2048, depthwise_conv(10240, 2048, 4))
    )

    def gdn(t, hk=16, hv=48, dk=128, dv=128):
        def build():
            q = mx.random.normal((1, t, hk, dk)).astype(bf)
            k = mx.random.normal((1, t, hk, dk)).astype(bf)
            v = mx.random.normal((1, t, hv, dv)).astype(bf)
            g = mx.sigmoid(mx.random.normal((1, t, hv))).astype(bf)
            beta = mx.sigmoid(mx.random.normal((1, t, hv))).astype(bf)
            state = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
            mx.eval(q, k, v, g, beta, state)
            return lambda: mx.fast.gated_delta_update(q, k, v, g, beta, state, None)[0]

        return build

    out.append(
        (
            "27b GDN core chunked gated_delta_update H16/48 D128 (prefill)",
            2048,
            gdn(2048),
        )
    )
    out.append(
        ("27b GDN core chunked gated_delta_update H16/48 D128, 64 rows", 64, gdn(64))
    )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    import mlx.core as mx
    import mlx.nn as nn

    lib = ctypes.CDLL(LIB)
    lib.metalrt_cap_end.restype = ctypes.c_int
    lib.metalrt_profile.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.metalrt_profile.restype = ctypes.c_int
    results = []
    for label, rows, build in probes(mx, nn):
        if a.only and a.only not in label:
            continue
        try:
            run = build()
            mx.eval(run())
            mx.synchronize()
            lib.metalrt_cap_begin()
            mx.eval(run())
            mx.synchronize()
            count = lib.metalrt_cap_end()
            buf = ctypes.create_string_buffer(1 << 17)
            size = lib.metalrt_profile(60, buf, len(buf))
            lib.metalrt_cap_free()
            profile = (
                json.loads(buf.value[:size])
                if 0 < size < len(buf)
                else {"error": f"profile size {size}"}
            )
            row = {"label": label, "rows": rows, "captured": count}
            if "top" in profile:
                s = summarize(profile)
                row.update(s, verdict=verdict(s))
                flops = getattr(build, "flops", None)
                kernel_us = sum(
                    float(t["total_us"])
                    for t in profile["top"]
                    if "accum" not in t["name"]
                    and any(
                        m in t["name"].lower()
                        for m in ("qmm", "gemm", "attention", "gather")
                    )
                )
                if flops and kernel_us > 0:
                    row["tflops"] = round(flops / (kernel_us * 1e-6) / 1e12, 1)
            else:
                row["error"] = profile.get("error", "no profile")
        except Exception as exc:  # noqa: BLE001 - a probe that fails is a result, not a crash
            row = {
                "label": label,
                "rows": rows,
                "error": f"{type(exc).__name__}: {exc}",
            }
        results.append(row)
        print(
            f"{row['label'][:70]:70} M={rows:<5} {row.get('verdict', row.get('error'))} tf={row.get('tflops')} {[k[0][:34] for k in row.get('kernels', [])][:3]}",
            flush=True,
        )
        mx.clear_cache()
    Path(a.out).write_text(json.dumps(results, indent=1))
    return 1 if any("error" in r for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
