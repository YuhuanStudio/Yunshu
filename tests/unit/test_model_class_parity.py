"""A model loaded alone runs the same kernels, declines the same things and gives the same logits as before models had
their own method tables (SPEC-170). The reference is the tree of the commit before it, run in its own process; nothing is
written by hand. Needs Metal and the tiny checkpoints."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BASE = os.environ.get("YUNSHU_PARITY_BASE", "b54782735")
MODELS = Path(os.environ.get("YUNSHU_TINY_MODELS", "/Volumes/Micron/models/tiny"))
RUNNER = REPO / "tests" / "support" / "parity170_run.py"
CASES = [
    ("qwen4_moe", "off"),
    ("qwen4_moe", "mtp"),
    ("qwen35", "off"),
    ("qwen35", "mtp"),
    ("qwen35_moe", "off"),
]


@pytest.fixture(scope="module")
def base_tree(tmp_path_factory):
    tree = tmp_path_factory.mktemp("base")
    made = subprocess.run(
        f"git -C {REPO} archive {BASE} python | tar -x -C {tree}",
        shell=True,
        capture_output=True,
        text=True,
    )
    if made.returncode or not (tree / "python").is_dir():
        pytest.skip(f"no reference tree {BASE}: {made.stderr[-200:]}")
    return tree


def _run(tree: Path, model: str, draft: str, out: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(tree / "python")}
    done = subprocess.run(
        [sys.executable, str(RUNNER), str(MODELS / model), draft, str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(out.read_text())


@pytest.mark.parametrize("model,draft", CASES)
def test_a_model_alone_runs_as_before(model, draft, base_tree, tmp_path):
    import mlx.core as mx

    if not mx.metal.is_available() or os.environ.get("YUNSHU_TEST_CPU") == "1":
        pytest.skip("needs Metal")
    if not (MODELS / model / "config.json").is_file():
        pytest.skip(f"tiny checkpoint {model} not here")
    base = _run(base_tree, model, draft, tmp_path / "base.json")
    again = _run(base_tree, model, draft, tmp_path / "again.json")
    for key in ("fallbacks", "engagement", "tokens", "logits"):
        assert base[key] == again[key], f"the reference itself varies in {key}"
    cand = _run(REPO, model, draft, tmp_path / "cand.json")
    assert cand["fallbacks"] == base["fallbacks"]
    assert cand["engagement"] == base["engagement"]
    assert cand["tokens"] == base["tokens"]
    assert cand["logits"] == base["logits"], _first_difference(base, cand)
    # a per-instance method table costs no call on the decode path
    assert cand["calls_per_step"] <= base["calls_per_step"] * 1.02, (
        base["calls_per_step"],
        cand["calls_per_step"],
        sorted(
            (
                (round(n - base["calls_by"].get(k, 0), 1), k)
                for k, n in cand["calls_by"].items()
            ),
            reverse=True,
        )[:12],
    )


def _first_difference(base: dict, cand: dict) -> str:
    pairs = zip(base["logits"], cand["logits"], strict=False)
    at = next((i for i, (a, b) in enumerate(pairs) if a != b), None)
    return (
        f"first differing logits {at} of {len(base['logits'])} / {len(cand['logits'])}"
    )
