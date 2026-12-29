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
NEGATIVE_CONTROL_BASELINE: set[str] = (
    set()
)  # 16 of 28 kinds had no control at the first run (11-20); all 16 have one now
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
    assert not missing, (
        f"executor kinds with no negative control (a test that makes them FAIL): {sorted(missing)}"
    )
    stale = NEGATIVE_CONTROL_BASELINE & covered
    assert not stale, (
        f"baseline kinds that now have a control: remove them from NEGATIVE_CONTROL_BASELINE: {sorted(stale)}"
    )
    assert kinds >= NEGATIVE_CONTROL_BASELINE, (
        "baseline names a kind that no longer exists"
    )


def test_saved_gate_controls_detect_token_flip_slowdown_and_same_trace_body_change():
    """Standing controls replay recorded numeric evidence, not executor-kind names."""
    import copy
    import hashlib
    import json

    from yunshu_verify import ab, pairedspeed, refactorgate, scoreboard

    fixture = Path(__file__).parents[1] / "fixtures/verify/gate_controls.json"
    saved = json.loads(fixture.read_text())
    verdicts = []
    for key, expected in (("aa", "PASS"), ("slowdown", "FAIL")):
        record = saved[key]
        pairs = record["pairs"]
        row = pairedspeed.summarize(
            pairedspeed.Workload("decode", tag="prose"),
            [p["base"] for p in pairs],
            [p["cand"] for p in pairs],
            residency=[p["residency"] for p in pairs],
        )
        status = pairedspeed.overall([row])[0]
        assert status == expected, row
        overall, code = ab.overall([{"name": "speed", "status": status}], ["speed"])
        assert overall == expected and code == (0 if expected == "PASS" else 1)
        verdicts.append(
            {
                "label": key,
                "base": {"commit": "same" if key == "aa" else "base"},
                "cand": {"commit": "same" if key == "aa" else "cand"},
                "base_env": {},
                "cand_env": {},
                "overall": overall,
                "stages": [{"name": "speed", "status": status}],
            }
        )
    sb = scoreboard.scoreboard(verdicts)
    assert sb["overall"] == {"PASS": 1, "FAIL": 1}
    assert sb["aa_runs"] == 1 and sb["aa_fail_runs"] == 0

    capture = saved["identity"]
    assert ab.compare_digests(capture, copy.deepcopy(capture), strict=True)["ok"]
    changed = copy.deepcopy(capture)
    changed["prompt"]["tokens"][1] += 1
    changed["prompt"]["digest"] = hashlib.sha256(
        json.dumps(changed["prompt"]["tokens"]).encode()
    ).hexdigest()
    result = ab.compare_digests(capture, changed, strict=True)
    assert not result["ok"] and "tokens differ at position 1" in result["mismatches"][0]

    same_trace = saved["same_trace"]
    for path in saved["changed_body_paths"]:
        differs = refactorgate.runtime_may_differ("base", "cand", lambda *_: [path])
        assert not refactorgate.equivalent_everywhere([same_trace], differs)
        assert refactorgate.prefill_skips(
            ["speed"], [same_trace], runtime_differs=differs
        )[:2] == ([], [])
