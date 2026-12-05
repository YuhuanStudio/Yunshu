"""load_script must not leak a loaded script into ``sys.modules`` (collection-order independence)."""

from __future__ import annotations

import contextlib
import sys

from tests.support.harness_path import load_script


def test_load_script_leaves_no_module_behind(tmp_path):
    p = tmp_path / "leaky_probe.py"
    p.write_text(
        "import dataclasses\n@dataclasses.dataclass\nclass A:\n    x: int = 1\nVALUE = A().x\n"
    )
    mod = load_script("leaky_probe_unit", p)
    assert mod.VALUE == 1
    assert "leaky_probe_unit" not in sys.modules


def test_load_script_restores_a_previous_entry(tmp_path, monkeypatch):
    sentinel = object()
    monkeypatch.setitem(sys.modules, "leaky_probe_prev", sentinel)
    p = tmp_path / "prev.py"
    p.write_text("V = 2\n")
    assert load_script("leaky_probe_prev", p).V == 2
    assert sys.modules["leaky_probe_prev"] is sentinel


def test_load_script_cleans_up_when_the_script_raises(tmp_path):
    p = tmp_path / "boom.py"
    p.write_text("raise RuntimeError('x')\n")
    with contextlib.suppress(RuntimeError):
        load_script("leaky_probe_boom", p)
    assert "leaky_probe_boom" not in sys.modules
