"""Paired quality verdict of ``yunshu-verify quality`` (CPU, numpy): candidate vs base, both against the reference arm.

python -m kldcap.quality --ref DIR --base DIR --cand DIR [--decode-steps N]

Per window (the pairing unit): KLD(ref||arm), top-1 agreement with the reference's top-1, and the teacher-forced NLL of the true next token.
The candidate's per-window difference to the base (cand - base) gets a mean and a 95 % interval (t-based, n windows):
  KLD   margin = 0.03 x base KLD + 0.0005         NLL (perplexity) margin = 0.01 nats      top-1 margin = max(top1 noise, 0.003)
PASS when every upper bound sits inside its margin; FAIL when a lower bound lies beyond a margin (confidently worse);
INCONCLUSIVE otherwise or when the reference did not engage (fail closed).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

NLL_MARGIN = 0.01
KLD_REL = 0.03  # relative KLD margin (the decode capture is deterministic: the margin is the arithmetic noise of an equal-quality kernel swap, ~0.0003)
EPS = 0.0005
MIN_WINDOWS = 4  # paired windows a (category) verdict needs
TOP1_FLOOR = 0.003
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 8: 2.31, 10: 2.23, 20: 2.09, 30: 2.05, 60: 2.0, 10**9: 1.96}


def t_crit(df: int) -> float:
    for k in sorted(T95):
        if df <= k:
            return T95[k]
    return 1.96


def paired(diff: np.ndarray) -> dict:
    """mean and 95 % interval of per-window differences."""
    n = len(diff)
    m = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else float("inf")
    h = t_crit(n - 1) * se
    return dict(mean=m, lo=m - h, hi=m + h, n=n)


def per_window(ref: dict, arm: dict, metrics) -> dict:
    kld, t1, nll, p99, ids = [], [], [], [], []
    for wid in sorted(ref):
        k = metrics.kld_per_position(ref[wid], arm[wid])
        ids.append(wid)
        p99.append(np.quantile(k, 0.99))
        kld.append(k.mean())
        t1.append(metrics.top1_agreement(ref[wid], arm[wid]).mean())
        nll.append(-np.nanmean(arm[wid].next_lp[:-1]))
    return dict(kld=np.array(kld), top1=np.array(t1), nll=np.array(nll), p99=np.array(p99), ids=ids)


def judge(base: dict, cand: dict, eps: float, top1_noise: float) -> dict:
    """base / cand: per_window() dicts. Returns the stats and the verdict."""
    n = len(base["kld"])
    if n < MIN_WINDOWS or len(cand["kld"]) != n:
        return dict(verdict="INCONCLUSIVE", reasons=[f"only {n} paired windows"])
    k_margin = KLD_REL * float(base["kld"].mean()) + eps
    t_margin = max(top1_noise, TOP1_FLOOR)
    d_kld = paired(cand["kld"] - base["kld"])
    d_nll = paired(cand["nll"] - base["nll"])
    d_t1 = paired(base["top1"] - cand["top1"])  # positive = candidate agrees with the reference less
    d_p99 = paired(cand["p99"] - base["p99"])
    p99_margin = 0.1 * float(base["p99"].mean()) + 5 * eps  # the tail: positions, not windows, are heavy-tailed
    checks = {"kld": (d_kld, k_margin), "nll": (d_nll, NLL_MARGIN), "top1": (d_t1, t_margin), "kld_p99": (d_p99, p99_margin)}
    worst_b, worst_c = float(base["kld"].max()), float(cand["kld"].max())
    worst_margin = 0.1 * worst_b + eps
    worse = [k for k, (d, m) in checks.items() if d["lo"] > m]
    unsure = [k for k, (d, m) in checks.items() if d["hi"] > m and k not in worse]
    reasons = [f"{k}: {checks[k][0]['mean']:+.5f} [{checks[k][0]['lo']:+.5f}, {checks[k][0]['hi']:+.5f}] vs margin {checks[k][1]:.5f}" for k in worse + unsure]
    if worst_c > worst_b + worst_margin:  # the worst document must not rise: a mean can hide a broken subset
        worse.append("worst_window_kld")
        reasons.append(f"worst window KLD {worst_c:.5f} > base {worst_b:.5f} + {worst_margin:.5f}")
    verdict = "FAIL" if worse else ("INCONCLUSIVE" if unsure else "PASS")
    return dict(
        verdict=verdict,
        reasons=reasons,
        margins=dict(kld=k_margin, nll=NLL_MARGIN, top1=t_margin),
        paired=dict(kld=d_kld, nll=d_nll, top1_base_minus_cand=d_t1, kld_p99=d_p99),
        worst_window_kld=dict(base=worst_b, cand=worst_c),
    )


def subset(pw: dict, group: str) -> dict:
    keep = [i for i, w in enumerate(pw["ids"]) if w.split("-")[0] == group]
    return {k: (v[keep] if k != "ids" else [pw["ids"][i] for i in keep]) for k, v in pw.items()}


def judge_all(base: dict, cand: dict, eps: float, top1_noise: float) -> dict:
    """The overall verdict and one per category (the window id's prefix); the gate is the worst of them (FAIL > INCONCLUSIVE > PASS)."""
    out = judge(base, cand, eps, top1_noise)
    groups = sorted({w.split("-")[0] for w in base["ids"]})
    out["categories"] = {g: judge(subset(base, g), subset(cand, g), eps, top1_noise) for g in groups}
    rank = {"PASS": 0, "INCONCLUSIVE": 1, "FAIL": 2}
    worst = max([out["verdict"], *(c["verdict"] for c in out["categories"].values())], key=rank.get)
    out["overall_verdict"] = out["verdict"]
    out["verdict"] = worst
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    for n in ("ref", "base", "cand"):
        p.add_argument(f"--{n}", required=True)
    p.add_argument("--decode-steps", type=int, default=0)
    p.add_argument("--eps", type=float)
    p.add_argument("--top1-noise", type=float)
    a = p.parse_args(argv)
    import os

    os.environ["KLD_CORPUS"] = "quality"
    from . import corpus, metrics, stage

    manifest = corpus.load_manifest()
    arms = {n: stage.load_arm(Path(getattr(a, n)), manifest, a.decode_steps, True) for n in ("ref", "base", "cand")}
    noise = stage.noise()
    eps = a.eps if a.eps is not None else EPS
    t1n = a.top1_noise if a.top1_noise is not None else noise["top1_noise"]
    try:
        engaged = stage.ref_engagement(arms["ref"])
        for n in ("base", "cand"):
            metrics.summarize(arms["ref"], arms[n])  # fails closed on missing windows / position mismatch
    except RuntimeError as exc:
        print(json.dumps(dict(verdict="INCONCLUSIVE", reasons=[str(exc)])))
        return 0
    pb = per_window(arms["ref"], arms["base"], metrics)
    pc = per_window(arms["ref"], arms["cand"], metrics)
    if float(pb["kld"].mean()) == 0 and float(pc["kld"].mean()) == 0:
        print(json.dumps(dict(verdict="INCONCLUSIVE", reasons=["KLD(ref||base) and KLD(ref||cand) are exactly 0: the reference did not engage"])))
        return 0
    out = judge_all(pb, pc, eps, t1n)
    ppl = lambda x: float(math.exp(x.mean()))  # noqa: E731
    out.update(
        ref_attention_calls=engaged,
        windows=len(pb["kld"]),
        positions=int(sum(len(arms["ref"][w].ids) for w in arms["ref"])),
        differing_windows=int((np.abs(pc["kld"] - pb["kld"]) > 0).sum()),
        base=dict(kld=float(pb["kld"].mean()), top1=float(pb["top1"].mean()), ppl=ppl(pb["nll"])),
        cand=dict(kld=float(pc["kld"].mean()), top1=float(pc["top1"].mean()), ppl=ppl(pc["nll"])),
        ref_ppl=float(np.exp(np.mean([-np.nanmean(arms["ref"][w].next_lp[:-1]) for w in sorted(arms["ref"])]))),
        noise_source=noise["source"],
    )
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
