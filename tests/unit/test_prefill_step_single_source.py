"""PREFILL_STEP has one definition (memory_admission); every user imports it from there."""

import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _assigns(path: Path, name: str) -> int:
    tree = ast.parse(path.read_text())
    return sum(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
        for n in tree.body
    )


def test_prefill_step_is_defined_once():
    defs = {p.name: _assigns(p, "PREFILL_STEP") for p in ENGINE.glob("*.py")}
    assert {k: v for k, v in defs.items() if v} == {"memory_admission.py": 1}


def test_engine_reads_it_from_memory_admission():
    src = (ENGINE / "runner_build.py").read_text()
    assert "from .memory_admission import PREFILL_STEP" in src
    assert "from .batch_runner import PREFILL_STEP" not in src
