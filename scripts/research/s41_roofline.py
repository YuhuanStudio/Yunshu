"""SPEC-41 roofline for MiniMax-H3 on Apple Silicon: DiT FLOPs / step, weight-streaming floor, VAE + encoder cost.

Pure arithmetic (no MLX). Geometry is read from the H3 config (50 blocks, hidden 5376, 56x128 attention, gated MLP
14336, packed sequence = text + video + audio tokens). Run: ``python scripts/research/s41_roofline.py [--tflops X]``.

The two machine constants default to the M5 Max (40-core GPU, 128 GB): memory bandwidth 614 GB/s (Apple spec) and a
sustained dense bf16/fp16 matmul rate that ``scripts/research/s41_matmul_calib.py`` measures in a gpuq window
(``--tflops`` overrides the placeholder below with that measurement).
"""

from __future__ import annotations

import argparse

HIDDEN, LAYERS, HEADS, HEAD_DIM, FFN = 5376, 50, 56, 128, 14336
ATTN_DIM = (
    HEADS * HEAD_DIM
)  # 7168 (q, k, v are each 7168 wide: qkv_proj is [21504, 5376])
ADALN_OUT, TIME_DIM = (
    96768,
    2688,
)  # per block: one [96768, 2688] projection of the time embedding (13B params total)
REFINER_LAYERS = 2
VIDEO_PATCH_PX = 32  # 16x spatial VAE, 1x2x2 patch
AUDIO_TOKENS_PER_S = 40
FPS = 24

# per-token linear parameters of one block (qkv + out + gated fc1 + fc2)
BLOCK_LINEAR_PARAMS = (
    HIDDEN * 3 * ATTN_DIM + ATTN_DIM * HIDDEN + HIDDEN * 2 * FFN + FFN * HIDDEN
)
ADALN_PARAMS = TIME_DIM * ADALN_OUT


def latent_frames(frames: int) -> int:
    """H3 video VAE: 17n+5 pixel frames -> 5n+2 latent frames."""
    return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2


def pixel_frames(seconds: float) -> int:
    n = int(seconds * FPS)
    while n % 17 != 5:
        n += 1
    return n


def tokens(width: int, height: int, seconds: float, text: int = 1024) -> dict[str, int]:
    video = (
        latent_frames(pixel_frames(seconds))
        * (width // VIDEO_PATCH_PX)
        * (height // VIDEO_PATCH_PX)
    )
    audio = int(seconds * AUDIO_TOKENS_PER_S)
    return {"text": text, "video": video, "audio": audio, "total": text + video + audio}


def step_flops(n_tokens: int) -> dict[str, float]:
    """FLOPs of one DiT forward over a packed sequence of ``n_tokens`` (2 FLOP per MAC)."""
    linear = 2.0 * n_tokens * BLOCK_LINEAR_PARAMS * LAYERS
    attn = (
        4.0 * n_tokens * n_tokens * ATTN_DIM * LAYERS
    )  # QK^T and PV, full (non-causal) attention
    refiner = (
        2.0 * 1024 * BLOCK_LINEAR_PARAMS * REFINER_LAYERS
        + 4.0 * 1024**2 * ATTN_DIM * REFINER_LAYERS
    )
    return {
        "linear": linear,
        "attn": attn,
        "refiner": refiner,
        "total": linear + attn + refiner,
    }


def weight_bytes(bits: int) -> dict[str, float]:
    per = (
        bits / 8 * (1 + 2 * 2 / 64 / (bits / 8))
    )  # weight + bf16 scale + bf16 bias per group of 64
    trunk = BLOCK_LINEAR_PARAMS * LAYERS * per
    adaln = ADALN_PARAMS * LAYERS * per
    return {"trunk": trunk, "adaln": adaln, "total": trunk + adaln}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tflops",
        type=float,
        default=63.0,
        help="sustained dense matmul TFLOPS (M5 Max, measured: bf16 61-63, q8 qmm 63-64)",
    )
    ap.add_argument("--bw", type=float, default=614.0, help="memory bandwidth GB/s")
    ap.add_argument(
        "--attn-eff",
        type=float,
        default=0.73,
        help="attention rate / matmul rate (measured 49 / 46.6 / 42.2 TFLOPS at 4k / 16k / 32k tokens)",
    )
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument(
        "--ssd", type=float, default=6.0, help="SSD read GB/s for block streaming"
    )
    a = ap.parse_args()

    print(
        f"block linear params {BLOCK_LINEAR_PARAMS / 1e6:.1f}M x {LAYERS}; adaln {ADALN_PARAMS / 1e6:.1f}M x {LAYERS}"
    )
    print(
        f"GFLOP per token per forward (linear only): {2 * BLOCK_LINEAR_PARAMS * LAYERS / 1e9:.1f}"
    )
    for bits in (8, 4):
        w = weight_bytes(bits)
        print(
            f"q{bits}: trunk {w['trunk'] / 1e9:.1f} GB, adaln {w['adaln'] / 1e9:.1f} GB (needs only the time embedding: "
            f"read once per step or precomputed), total {w['total'] / 1e9:.1f} GB; "
            f"HBM floor/step {w['total'] / (a.bw * 1e9) * 1e3:.0f} ms (all) / {w['trunk'] / (a.bw * 1e9) * 1e3:.0f} ms (trunk); "
            f"SSD-stream floor/step {w['trunk'] / (a.ssd * 1e9):.1f} s"
        )
    print(
        f"\nceiling uses {a.tflops} TFLOPS matmul, attention at {a.attn_eff:.0%} of it, {a.steps} steps, 1 forward/step"
    )
    print(
        "res    secs  text+video+audio=tokens    TFLOP lin/attn     s/step(compute)  s/step(floor q8 mem)  clip(20 steps)"
    )
    for label, w, h in (("480p", 848, 480), ("720p", 1280, 720)):
        w, h = w // 32 * 32, h // 32 * 32
        for secs in (2, 5, 15):
            t = tokens(w, h, secs)
            f = step_flops(t["total"])
            sec = f["linear"] / (a.tflops * 1e12) + (f["attn"] + f["refiner"]) / (
                a.tflops * a.attn_eff * 1e12
            )
            mem = weight_bytes(8)["total"] / (a.bw * 1e9)
            print(
                f"{label} {w}x{h} {secs:>3}s {t['text']}+{t['video']}+{t['audio']}={t['total']:>6}   "
                f"{f['linear'] / 1e12:7.0f}/{f['attn'] / 1e12:7.0f}     {max(sec, mem):7.1f}          {mem:5.2f}           "
                f"{max(sec, mem) * a.steps:7.0f} s"
            )


if __name__ == "__main__":
    main()
