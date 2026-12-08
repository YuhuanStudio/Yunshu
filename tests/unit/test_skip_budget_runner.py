"""The hosted runner's skip budget covers what ci-local's runner emulation skips (ci-local judges its own baseline and
bypasses the pytest budget, so this is the guard that the two agree)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_runner_budget_covers_the_emulated_runner_baseline():
    runner = int((ROOT / "tests/unit/skip_budget_runner.txt").read_text().split()[0])
    emulated = json.loads((ROOT / "scripts/dev/ci_skip_baseline.json").read_text())[
        "paravirtual"
    ]
    assert runner >= emulated
