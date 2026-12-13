"""SPEC-31 window driver: the pure pieces (victim combination, powermetrics parsing, rank agreement, recall) and the CPU dry path."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts/research"))
sys.path.insert(0, str(ROOT / "python"))
spec = importlib.util.spec_from_file_location(
    "s31_window", ROOT / "scripts/research/s31_window.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules["s31_window"] = m
spec.loader.exec_module(m)


def _sum(alone, during, gap):
    return {
        "llm_alone_tps": alone,
        "llm_during_tps": during,
        "max_gap_during_ms": gap,
        "p95_gap_alone_ms": 15.0,
    }


def test_combine_victims_sums_rates_and_takes_the_worst_gap():
    r = m.combine_victims([_sum(100.0, 90.0, 40.0), _sum(100.0, 70.0, 120.0)])
    assert (
        r["llm_kept"] == 0.8
        and r["max_gap_during_ms"] == 120.0
        and r["llm_alone_tps"] == 200.0
    )
    assert (
        m.combine_victims([{"llm_alone_tps": None, "llm_during_tps": None}])["llm_kept"]
        is None
    )


def test_parse_powermetrics_means():
    text = "ANE Power: 100 mW\nGPU Power: 20 mW\nANE Power: 300 mW\nGPU HW active residency:  5.0%\n"
    assert m.parse_powermetrics(text) == {
        "ane_mw": 200.0,
        "gpu_mw": 20.0,
        "gpu_active_pct": 5.0,
    }
    assert m.parse_powermetrics("nothing") == {}


def test_rank_agreement():
    a = np.array([3.0, 1.0, 2.0])
    assert m.rank_agreement(a, a * 5)["order_same"] is True
    r = m.rank_agreement(a, np.array([1.0, 3.0, 2.0]))
    assert r["top1_same"] is False and r["order_same"] is False
    p = m.rank_agreement(
        np.array([0.9, 0.5, 0.01]), np.array([3.0, 0.2, -4.0])
    )  # probabilities vs logits
    assert (
        p["order_same"] is True
        and p["logit_pearson"] > 0.99
        and p["top3_set_same"] is True
    )


def test_recall_at_k_identical_and_noisy():
    rng = np.random.default_rng(0)
    c = rng.normal(size=(200, 16)).astype(np.float32)
    q = rng.normal(size=(10, 16)).astype(np.float32)
    assert m.recall_at_k(q, c, q, c)["recall@10"] == 1.0
    assert (
        m.recall_at_k(q, c, q, c + rng.normal(size=c.shape).astype(np.float32) * 5)[
            "recall@10"
        ]
        < 0.5
    )


def test_corpus_is_deterministic_and_large_enough():
    a = m.build_corpus(ROOT)
    assert (
        len(a["chunks"]) >= 1000
        and len(a["queries"]) == 100
        and a == m.build_corpus(ROOT)
    )


def test_dry_path_builds_the_cell_list_without_a_server(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/research/s31_window.py"), "--dry", "--cache", str(tmp_path), "--out", str(tmp_path / "o"),
         "--work", str(tmp_path), "--cells", "none,gpu:embed,ane:q3embed,recall", "--tree", str(ROOT)],
        capture_output=True, text=True, timeout=120, env={"PYTHONPATH": str(ROOT / "python"), "PATH": "/usr/bin:/bin"},
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-500:]
    assert "'chunks'" in r.stdout
