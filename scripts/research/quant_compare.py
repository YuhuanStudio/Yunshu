"""Quantization comparison, CPU only: per-token KLD / top-1 / perplexity delta of captured windows against a reference capture, and paired accuracy
differences between two ``quant_eval.py`` result files.

    quant_compare.py kld --ref DIR --arm DIR [--boot 2000]       (DIR: capture.py cache dirs of <window id>.npz)
    quant_compare.py acc --a F.json --b F.json --task mmlu_pro   (paired difference b - a with a bootstrap interval and McNemar exact p)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.kldcap import metrics  # noqa: E402


def load_dir(d: Path) -> dict[str, metrics.Window]:
    out = {}
    for f in sorted(d.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        out[f.stem] = metrics.Window(z["ids"], z["lp"], z["next_lp"], z["tokens"])
    return out


def boot_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """95% interval of the mean of per-window values (window = the resampling unit; positions inside a window are correlated)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (n, len(values)))
    m = values[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def load_items(files: str, task: str) -> list[dict]:
    """Items of a task from comma-separated result files (parts of one sample)."""
    return [
        i
        for f in files.split(",")
        for i in json.loads(Path(f).read_text())["tasks"][task]["items"]
    ]


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided p of discordant counts b (a only right) and c (b only right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def paired_acc(a: list[dict], b: list[dict], boot: int = 4000, seed: int = 0) -> dict:
    da = {i["id"]: i["correct"] for i in a if "correct" in i}
    db = {i["id"]: i["correct"] for i in b if "correct" in i}
    ids = sorted(set(da) & set(db))
    x = np.array([da[i] for i in ids], dtype=float)
    y = np.array([db[i] for i in ids], dtype=float)
    diff = y - x
    rng = np.random.default_rng(seed)
    bs = diff[rng.integers(0, len(diff), (boot, len(diff)))].mean(axis=1)
    return dict(
        n=len(ids),
        diff=float(diff.mean()),
        ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
        a_only=int(((x == 1) & (y == 0)).sum()),
        b_only=int(((x == 0) & (y == 1)).sum()),
        mcnemar_p=mcnemar_p(
            int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        ),
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kld")
    k.add_argument("--ref", required=True)
    k.add_argument("--arm", required=True)
    a = sub.add_parser("acc")
    a.add_argument("--a", required=True)
    a.add_argument("--b", required=True)
    a.add_argument("--task", required=True)
    args = p.parse_args(argv)
    if args.cmd == "kld":
        ref, arm = load_dir(Path(args.ref)), load_dir(Path(args.arm))
        s = metrics.summarize(ref, arm)
        s["kld_mean_ci95_over_windows"] = boot_ci(np.array(s["window_kld_mean"]))
        print(json.dumps(s))
    else:
        ja, jb = (json.loads(Path(f).read_text()) for f in (args.a, args.b))
        print(
            json.dumps(
                paired_acc(
                    ja["tasks"][args.task]["items"], jb["tasks"][args.task]["items"]
                )
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
