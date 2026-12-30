"""A registered test must pass and execute the claimed change, without trusting names."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from yunshu_verify import diffrun
from yunshu_verify import quality_coverage as qc


def tree(tmp):
    pkg = tmp / "python/yunshu_engine"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "cache.py").write_text("LIMIT = 4\ndef store(x):\n    return x + LIMIT\n")
    (tmp / "tests").mkdir()
    (tmp / "tests/test_store.py").write_text(
        "from yunshu_engine.cache import store\ndef test_it():\n    assert store(2) == 6\n"
    )
    (tmp / qc.TABLE).parent.mkdir(parents=True)
    (tmp / qc.TABLE).write_text(
        json.dumps({"yunshu_engine/cache.py:store": ["tests/test_store.py::test_it"]})
    )
    return tmp


def test_exact_mapping_and_changed_lines_are_required(tmp_path):
    t = tree(tmp_path)
    unit = diffrun.Unit("yunshu_engine/cache.py", "store", "block", [(3, 3)])
    assert qc.load(t) == {
        "yunshu_engine/cache.py:store": ["tests/test_store.py::test_it"]
    }
    assert qc._exercised(unit, {3}, t)
    assert not qc._exercised(unit, {1}, t)
    constant = diffrun.Unit(unit.file, "<module>", "constant", [(1, 1)], ("LIMIT",))
    assert not qc._exercised(constant, {1}, t)
    assert qc._exercised(constant, {3}, t)
    (t / qc.TABLE).write_text(json.dumps({"*:store": ["tests/test_store.py::test_it"]}))
    with pytest.raises(diffrun.WaiverError, match="exact"):
        qc.load(t)


def test_test_process_records_passing_failed_skipped_and_unrelated_tests(tmp_path):
    t = tree(tmp_path)
    (t / "tests/test_store.py").write_text("""import pytest
from yunshu_engine.cache import store

def test_it():
    assert store(2) == 6

def test_unrelated():
    assert True

def test_fail():
    assert store(2) == 7

@pytest.mark.skip(reason="no evidence")
def test_skip():
    store(2)
""")
    out = t / "out.json"
    import os

    p = subprocess.run(
        [sys.executable, str(Path(qc.__file__)), str(out), "tests/test_store.py"],
        cwd=t,
        env=dict(os.environ, PYTHONPATH=str(t / "python")),
        capture_output=True,
        text=True,
    )
    assert p.returncode == 1, p.stdout + p.stderr
    with out.open() as handle:
        got = json.load(handle)
    assert got["tests/test_store.py::test_it"]["passed"]
    assert 3 in got["tests/test_store.py::test_it"]["lines"]["yunshu_engine/cache.py"]
    assert (
        "yunshu_engine/cache.py"
        not in got["tests/test_store.py::test_unrelated"]["lines"]
    )
    assert not got["tests/test_store.py::test_fail"]["passed"]
    assert not got["tests/test_store.py::test_skip"]["passed"]


def test_executed_tests_remove_only_answered_reasons():
    unit = diffrun.Unit("yunshu_engine/cache.py", "store", "block", [(3, 3)])
    change = diffrun.Change([unit], set(), set(), [])
    e = diffrun.Evidence(
        False,
        ["1 of 1 changed blocks never ran in a scored request", "idle counter"],
        change,
        {},
        [unit],
        [],
    )
    diffrun.apply_test_evidence(e, {unit.label(): "tests/test_store.py::test_it"})
    assert not e.ok and e.reasons == ["idle counter"]
    assert not e.missing
    assert e.doc()["covered_elsewhere"] == {
        unit.label(): "tests/test_store.py::test_it"
    }


def test_check_runs_the_candidate_test_and_holds_an_unexercised_block(tmp_path):
    t = tree(tmp_path)
    (t / "scripts").symlink_to(
        Path(__file__).resolve().parents[2] / "scripts", target_is_directory=True
    )
    (t / "tests/support").symlink_to(
        Path(__file__).resolve().parents[2] / "tests/support", target_is_directory=True
    )
    changed = diffrun.Unit("yunshu_engine/cache.py", "store", "block", [(3, 3)])
    unseen = diffrun.Unit("yunshu_engine/cache.py", "store", "block", [(4, 4)])
    covered, proof = qc.check(t, [changed, unseen])
    assert changed.label() in covered, proof
    assert unseen.label() not in covered
    assert proof["uncovered"] == [unseen.label()]


def test_oversized_store_accounts_for_only_the_append_bytes():
    from types import SimpleNamespace

    from yunshu_engine import apc_manager as apc

    calls = []
    manager = SimpleNamespace(
        _eviction_gain=lambda: 20,
        _persist_gap=lambda tokens, extra: 5,
        persist_min_gain=100,
        _prefill_rate=lambda: 1000,
        disk=SimpleNamespace(
            estimate_append_bytes=lambda cache, n, have, tokens: (
                calls.append((cache, n, have)) or apc.OVERSIZED_WRITE_BPS / 10
            )
        ),
        _due=lambda tokens, cache, gain, gap: (gain, gap),
    )
    cache = object()
    tokens = tuple(range(50))
    gain, gap = apc.YunshuAPCManager._oversized_write_due(manager, tokens, 0, cache)
    assert calls == [(cache, 50, 45)]
    assert (gain, gap) == (100, 5)


def test_a_class_change_needs_an_executed_method_not_just_its_definition(tmp_path):
    t = tree(tmp_path)
    (t / "python/yunshu_engine/cache.py").write_text(
        "class Store:\n    def read(self):\n        return 4\n"
    )
    unit = diffrun.Unit("yunshu_engine/cache.py", "Store", "bases", traceable=False)
    assert not qc._exercised(unit, {1, 2}, t)
    assert qc._exercised(unit, {3}, t)


def test_a_registered_setting_is_covered_where_it_is_read(tmp_path):
    engine = tmp_path / "python" / "yunshu_engine"
    engine.mkdir(parents=True)
    (engine / "settings.py").write_text('_add("YUNSHU_X", "int", 1)\n')
    (engine / "use.py").write_text(
        'def f(settings):\n    return settings.get("YUNSHU_X")\n'
    )
    unit = diffrun.Unit(
        "yunshu_engine/settings.py", "<module>", "constant", [(1, 1)], ("YUNSHU_X",)
    )
    assert not qc._exercised(unit, {1}, tmp_path, {"yunshu_engine/settings.py": {1}})
    assert qc._exercised(unit, set(), tmp_path, {"yunshu_engine/use.py": {2}})
    assert not qc._exercised(unit, set(), tmp_path, {"yunshu_engine/use.py": {1}})
