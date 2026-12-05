"""The paired verdict of ``yunshu-verify quality`` (scripts/kldcap/quality.py): PASS / FAIL / INCONCLUSIVE and the checked-in corpus."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import quality  # noqa: E402


def arm(kld, top1=0.9, nll=2.0, n=50, seed=0):
    r = np.random.default_rng(seed)
    return dict(
        kld=kld + r.normal(0, 0.0005, n),
        top1=top1 + r.normal(0, 0.002, n),
        nll=nll + r.normal(0, 0.003, n),
        p99=kld * 4 + r.normal(0, 0.002, n),
        ids=[f"{'prose' if i % 2 else 'code'}-{i}" for i in range(n)],
    )


def test_same_arm_passes():
    b = arm(0.05, seed=1)
    assert (
        quality.judge(b, {k: v.copy() for k, v in b.items()}, 0.002, 0.001)["verdict"]
        == "PASS"
    )


def test_clearly_worse_fails():
    assert (
        quality.judge(arm(0.05, seed=1), arm(0.12, seed=2), 0.002, 0.001)["verdict"]
        == "FAIL"
    )


def test_top1_drop_fails():
    assert (
        quality.judge(arm(0.05, seed=1), arm(0.05, top1=0.85, seed=2), 0.002, 0.001)[
            "verdict"
        ]
        == "FAIL"
    )


def test_noisy_is_inconclusive():
    b = arm(0.05, seed=1)
    b["kld"] = b["kld"] + np.random.default_rng(3).normal(0, 0.02, 50)
    c = {k: (v.copy() if k != "ids" else v) for k, v in b.items()}
    c["kld"] = np.random.default_rng(4).permutation(
        b["kld"]
    )  # same mean and worst window, other pairing: the interval is wide
    assert quality.judge(b, c, 0.0005, 0.001)["verdict"] == "INCONCLUSIVE"


def test_too_few_windows_inconclusive():
    b = arm(0.05, n=3)
    assert quality.judge(b, b, 0.002, 0.001)["verdict"] == "INCONCLUSIVE"


def test_corpus_shape():
    rows = [
        json.loads(x)
        for x in (ROOT / "scripts/data/quality_corpus.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 56
    assert {r["group"] for r in rows} == {"prose", "code", "math", "zh", "long"}
    assert all(500 <= r["tokens"] <= 530 for r in rows if r["group"] != "long")
    assert all(16900 <= r["tokens"] <= 17100 for r in rows if r["group"] == "long")


def test_worst_window_rising_fails():
    b = arm(0.05, seed=1)
    c = {
        k: (v.copy() if hasattr(v, "copy") and k != "ids" else v) for k, v in b.items()
    }
    c["kld"][3] += (
        0.2  # one broken document the mean (+0.004) and the other windows hide
    )
    out = quality.judge(b, c, 0.0005, 0.001)
    assert out["verdict"] == "FAIL" and any("worst" in r for r in out["reasons"])


def test_one_bad_category_fails_the_gate():
    b = arm(0.05, n=40, seed=1)
    c = {k: (v.copy() if k != "ids" else v) for k, v in b.items()}
    for i, w in enumerate(b["ids"]):
        if w.startswith("code"):
            c["kld"][i] += 0.05
    out = quality.judge_all(b, c, 0.0005, 0.001)
    assert out["categories"]["code"]["verdict"] == "FAIL" and out["verdict"] == "FAIL"
