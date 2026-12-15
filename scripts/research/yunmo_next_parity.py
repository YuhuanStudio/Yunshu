"""Compare the MLX Yunmo-Next port with reference logits from ``yunmo_next_ref_logits.py`` (fp32 checkpoint).

    python yunmo_next_parity.py --model DIR --ref ref.npz [--window 8]

Prints max |dlogit|, mean/max KL(ref || mlx) over positions and top-1 agreement; also checks that a
prefill + token-by-token decode through the layer caches equals the full forward. Exits nonzero on failure.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "python")


def load_fp32(root: Path, window: int | None):
    import mlx.core as mx

    from yunshu_engine.arch.yunmo_next.model import Model, ModelArgs

    cfg = json.loads((root / "config.json").read_text())
    if window:
        cfg["attention_window"] = window
    model = Model(ModelArgs.from_dict(cfg))
    weights = mx.load(str(root / "model.fp32.safetensors"))
    weights = model.sanitize(weights)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model


def kl(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    def logsm(x):
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))

    lr, lg = logsm(ref.astype(np.float64)), logsm(got.astype(np.float64))
    return (np.exp(lr) * (lr - lg)).sum(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--tol-abs", type=float, default=2e-3)
    a = ap.parse_args()
    import mlx.core as mx

    model = load_fp32(Path(a.model), a.window)
    ref = np.load(a.ref)
    ok = True
    for i in range(len([k for k in ref.files if k.startswith("ids")])):
        ids = ref[f"ids{i}"]
        want = ref[f"logits{i}"]
        got = np.array(model(mx.array(ids)[None])[0].astype(mx.float32))
        d = np.abs(got - want).max()
        k = kl(want, got)
        top1 = float((got.argmax(-1) == want.argmax(-1)).mean())
        print(
            f"prompt{i} T={len(ids)} max_abs={d:.3e} kl_mean={k.mean():.3e} kl_max={k.max():.3e} top1_match={top1:.3f}",
            flush=True,
        )
        ok &= bool(d <= a.tol_abs and top1 == 1.0)
        # cached: prefill T-6 tokens, then step the rest one by one
        n = len(ids) - 6
        cache = model.make_cache()
        outs = [np.array(model(mx.array(ids[:n])[None], cache=cache)[0])]
        for t in range(n, len(ids)):
            outs.append(np.array(model(mx.array(ids[t : t + 1])[None], cache=cache)[0]))
        cached = np.concatenate(outs, 0)
        dc = np.abs(cached - got).max()
        print(f"  cached-vs-full max_abs={dc:.3e}", flush=True)
        ok &= bool(dc <= a.tol_abs)
    print("PASS" if ok else "FAIL", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
