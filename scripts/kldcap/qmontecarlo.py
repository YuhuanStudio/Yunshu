"""Monte Carlo of the quality gate's statistics on synthetic per-token data (CPU only): false-FAIL rate of neutral candidates and the power
against known shifts, for the calibration -> verdict pipeline of ``qstats``.

    PYTHONPATH=scripts python -m kldcap.qmontecarlo [--reps N] [--neutral K] [--noise S]

Data model: a heavy-tailed per-token KLD (log-normal); an arm adds an independent per-token arithmetic perturbation (a reorder moves each
token's KLD by a relative amount ``--noise``); a regression multiplies it by ``1 + shift``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import qstats

DOMAINS = ["prose", "code", "math", "zh"]


def make_base(rng, windows=24, length=2048):
    n = windows * length
    kld = np.exp(rng.normal(-8.0, 2.0, n))
    reg = (
        rng.standard_t(3, n) * 0.05 * np.sqrt(kld / kld.mean())
    )  # the regret scale follows the KLD
    block = np.repeat(np.arange(n // qstats.BLOCK), qstats.BLOCK)
    stratum = np.repeat(np.arange(windows) % len(DOMAINS), length)
    tie = (
        rng.random(n) < 0.02
    )  # near-tied top-2 positions: the only ones whose top-1 can move
    top1 = np.where(tie & (rng.random(n) < 0.5), 0.0, 1.0)
    return dict(kld=kld, reg=reg, top1=top1, tie=tie, block=block, stratum=stratum)


def make_arm(rng, base, noise=0.15, shift=0.0, reg_shift=0.0):
    n = len(base["kld"])
    kld = base["kld"] * np.exp(rng.normal(0, noise, n)) * (1 + shift)
    reg = (
        base["reg"]
        + rng.normal(0, 0.02, n) * np.sqrt(base["kld"] / base["kld"].mean())
        + reg_shift
    )
    redraw = base["tie"] & (
        rng.random(n) < 0.5
    )  # half of the near-ties re-decide: a symmetric move
    top1 = np.where(redraw, np.where(rng.random(n) < 0.5, 0.0, 1.0), base["top1"])
    return qstats.ArmScores(kld, reg, top1, base["block"], base["stratum"])


def run(
    reps=30,
    neutral=5,
    boot=300,
    noise=0.15,
    seed=0,
    shifts=(0.0, 0.02, 0.05, 0.08, 0.15),
    windows=24,
):
    rng = np.random.default_rng(seed)
    raw = make_base(rng, windows)
    base = qstats.ArmScores(
        raw["kld"], raw["reg"], raw["top1"], raw["block"], raw["stratum"]
    )
    arms = {"base": base} | {f"n{i}": make_arm(rng, raw, noise) for i in range(neutral)}
    pairs = {}
    for a in arms:
        for b in arms:
            if a != b:
                pairs[(a, b)] = qstats.compare(arms[a], arms[b], DOMAINS, boot=boot)[
                    "tmax"
                ]
    cal = qstats.calibrate(pairs, list(arms), "base")
    out: dict = {"calibration": cal, "fail_rate": {}}
    for shift in shifts:
        fails = 0
        for _ in range(reps):
            cmp = qstats.compare(
                base, make_arm(rng, raw, noise, shift), DOMAINS, boot=boot
            )
            fails += qstats.verdict_path(cmp, cal["c"]) == "FAIL"
        out["fail_rate"][f"kld x{1 + shift:.2f}"] = fails / reps
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--neutral", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.15)
    p.add_argument("--windows", type=int, default=24)
    a = p.parse_args()
    print(
        json.dumps(run(a.reps, a.neutral, noise=a.noise, windows=a.windows), indent=1)
    )


if __name__ == "__main__":
    main()
