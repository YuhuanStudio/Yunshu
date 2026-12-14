"""SPEC-41: compare two runs of the same request (frames.npy uint8 (F, H, W, 3) + audio.npy float (2, S)): video PSNR /
mean absolute pixel difference / fraction of pixels that differ at all, audio relative L2 and correlation. CPU, numpy only.

    python scripts/research/s41_compare.py DIR_A DIR_B [--json out.json]     # A = candidate, B = reference
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def video_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    return {
        "frames_compared": n,
        "psnr_db": float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse)),
        "mean_abs_diff": float(np.mean(np.abs(a - b))),
        "pixels_differing": float(np.mean(a != b)),
        "max_abs_diff": float(np.max(np.abs(a - b))),
    }


def audio_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    n = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :n].astype(np.float64), b[..., :n].astype(np.float64)
    denom = max(float(np.linalg.norm(b)), 1e-12)
    corr = float(
        np.sum(a * b) / max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-12)
    )
    return {
        "samples_compared": n,
        "rel_l2": float(np.linalg.norm(a - b) / denom),
        "correlation": corr,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("reference")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = {}
    ca, ra = Path(a.candidate), Path(a.reference)
    out["video"] = video_metrics(np.load(ca / "frames.npy"), np.load(ra / "frames.npy"))
    out["audio"] = audio_metrics(np.load(ca / "audio.npy"), np.load(ra / "audio.npy"))
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
