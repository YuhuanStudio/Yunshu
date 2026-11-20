"""scripts/research/pytest_mxpeak.py: one memory row per test, peak reset after each (fake mx module, CPU)."""

import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import pytest_mxpeak as pm  # noqa: E402


class FakeMx:
    def __init__(self):
        self.peak, self.active, self.resets = 3 * 2**30, 2**30, 0

    def get_peak_memory(self):
        return self.peak

    def get_active_memory(self):
        return self.active

    def get_cache_memory(self):
        return 0

    def reset_peak_memory(self):
        self.resets += 1
        self.peak = self.active


def test_each_teardown_writes_a_row_and_resets_the_peak(tmp_path, monkeypatch):
    fake = FakeMx()
    monkeypatch.setattr(pm, "_mx", lambda: fake)
    out = tmp_path / "p.jsonl"
    monkeypatch.setenv("MXPEAK_OUT", str(out))
    pm.pytest_runtest_teardown(types.SimpleNamespace(nodeid="t::a"), None)
    fake.peak, fake.active = 70 * 2**30, 40 * 2**30
    pm.pytest_runtest_teardown(types.SimpleNamespace(nodeid="t::b"), None)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["nodeid"] for r in rows] == ["t::a", "t::b"] and rows[0][
        "peak_gib"
    ] == 3.0
    assert fake.resets == 2 and fake.peak == fake.active, (
        "the next row starts from the active memory"
    )
    top = pm.top(str(out), 1)[0]
    assert (
        top["nodeid"] == "t::b"
        and top["peak_gib"] == 70.0
        and top["active_growth_gib"] == 39.0
    )


def test_without_an_output_file_or_mlx_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("MXPEAK_OUT", raising=False)
    monkeypatch.setattr(pm, "_mx", lambda: FakeMx())
    pm.pytest_runtest_teardown(types.SimpleNamespace(nodeid="t::a"), None)
    monkeypatch.setenv("MXPEAK_OUT", str(tmp_path / "x.jsonl"))
    monkeypatch.setattr(pm, "_mx", lambda: None)
    pm.pytest_runtest_teardown(types.SimpleNamespace(nodeid="t::a"), None)
    assert not (tmp_path / "x.jsonl").exists()


def test_a_stub_left_in_sys_modules_does_not_replace_the_real_module(
    tmp_path, monkeypatch
):
    """The first M5 run: a test left a stub core module behind and every later teardown raised AttributeError."""
    fake = FakeMx()
    monkeypatch.setattr(pm, "_MX", [fake])
    monkeypatch.setitem(sys.modules, "mlx.core", types.ModuleType("mlx.core"))
    assert pm._mx() is fake
    monkeypatch.setenv("MXPEAK_OUT", str(tmp_path / "s.jsonl"))
    pm.pytest_runtest_teardown(types.SimpleNamespace(nodeid="t::a"), None)
    assert json.loads((tmp_path / "s.jsonl").read_text())["peak_gib"] == 3.0


def test_a_failing_read_is_a_row_with_the_error_not_a_test_failure(
    tmp_path, monkeypatch
):
    class Broken(FakeMx):
        def get_peak_memory(self):
            raise AttributeError("no get_peak_memory")

    monkeypatch.setattr(pm, "_mx", lambda: Broken())
    monkeypatch.setenv("MXPEAK_OUT", str(tmp_path / "e.jsonl"))
    pm.pytest_runtest_teardown(types.SimpleNamespace(nodeid="t::a"), None)
    assert "AttributeError" in json.loads((tmp_path / "e.jsonl").read_text())["error"]
