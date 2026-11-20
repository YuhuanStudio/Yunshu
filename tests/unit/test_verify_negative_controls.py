"""M16: every executor kind has a negative control: a test that feeds it a known-bad input and sees FAIL (or a refusal).

A test function counts as the control of kind K when it names K as a quoted string and asserts a failure ("FAIL", ``Fail`` or
``pytest.raises``). ``NEGATIVE_CONTROL_BASELINE`` lists the kinds that have none yet: the set only shrinks (a new executor kind without a
control fails here; a baseline entry that gained one must be removed).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402

TESTS = Path(__file__).parent
NEGATIVE_CONTROL_BASELINE: set[str] = {  # 16 of 28 kinds had no control at the first run (11-20)
    "agent_session", "card_probe", "chat_contract", "engagement_case", "error_sweep", "golden", "long_ladder", "memory_ladder",
    "modality", "quality_eval", "reasoning_split", "round_profile", "sdk_case", "soak", "tool_parse", "ws_case",
}  # fmt: skip
FAIL_MARKS = ('"FAIL"', "'FAIL'", "Fail", "pytest.raises")


def covered_kinds(kinds: set[str]) -> set[str]:
    covered: set[str] = set()
    for f in sorted(TESTS.glob("test_*.py")):
        if f.name == Path(__file__).name:
            continue
        src = f.read_text()
        if not any(m in src for m in FAIL_MARKS):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test"):
                body = ast.get_source_segment(src, fn) or ""
                if not any(m in body for m in FAIL_MARKS):
                    continue
                for k in kinds:
                    if f'"{k}"' in body or f"'{k}'" in body:
                        covered.add(k)
    return covered


def test_every_executor_kind_has_a_negative_control_or_is_on_the_shrinking_baseline():
    executors._load()
    kinds = set(executors._RUN)
    covered = covered_kinds(kinds)
    missing = kinds - covered - NEGATIVE_CONTROL_BASELINE
    assert not missing, f"executor kinds with no negative control (a test that makes them FAIL): {sorted(missing)}"
    stale = NEGATIVE_CONTROL_BASELINE & covered
    assert not stale, f"baseline kinds that now have a control: remove them from NEGATIVE_CONTROL_BASELINE: {sorted(stale)}"
    assert kinds >= NEGATIVE_CONTROL_BASELINE, "baseline names a kind that no longer exists"
