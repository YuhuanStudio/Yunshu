"""The HWV-4 bisect plugin: shards partition the modules, and each module writes one record with its own peak."""

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import hwv_mem_plugin as p  # noqa: E402


def test_shards_partition_the_modules():
    mods = [f"m{i}" for i in range(10)]
    parts = [p.shard_of(mods, f"{k}/3") for k in range(3)]
    assert set().union(*parts) == set(mods)
    assert sum(len(x) for x in parts) == 10
    with pytest.raises(ValueError):
        p.shard_of(mods, "3/3")


def test_one_record_per_module_with_the_peak_since_its_first_test(
    tmp_path, monkeypatch
):
    peak = {"v": 0}
    fake = types.SimpleNamespace(
        reset_peak_memory=lambda: peak.update(v=0),
        get_peak_memory=lambda: peak["v"],
        get_active_memory=lambda: 5,
        get_cache_memory=lambda: 7,
    )
    monkeypatch.setattr(p, "_mx", lambda: fake)
    out = tmp_path / "o.jsonl"
    p._STATE.update(module=None, left={"a": 2, "b": 1}, out=str(out))
    item = lambda n: types.SimpleNamespace(module=types.SimpleNamespace(__name__=n))  # noqa: E731
    p.pytest_runtest_setup(item("a"))
    peak["v"] = 100
    p.pytest_runtest_teardown(item("a"))
    assert not out.exists()  # one test of "a" is still to run
    p.pytest_runtest_setup(item("a"))
    p.pytest_runtest_teardown(item("a"))
    p.pytest_runtest_setup(item("b"))  # resets the counter: b's peak is not a's
    peak["v"] = 30
    p.pytest_runtest_teardown(item("b"))
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["module"], r["peak"]) for r in rows] == [("a", 100), ("b", 30)]
