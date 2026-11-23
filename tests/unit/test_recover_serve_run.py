import importlib.util
import sys
import types
from pathlib import Path

import pytest

RES = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(RES))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


srv = load("recover_serve_run", RES / "recover_serve_run.py")
site = load("recover_sitecustomize", RES / "recover_consts_site/sitecustomize.py")
mixed = load("recover_mixed_ttft", RES / "recover_mixed_ttft.py")


def test_expand_and_missing_overrides():
    assert srv.expand(
        ["c.py", "--url", "{url}/x", "{model}"], {"url": "U", "model": "M"}
    ) == ["c.py", "--url", "U/x", "M"]
    log = "RECOVER_CONSTS applied a.b.X=1\n"
    assert srv.missing_overrides("a.b.X=1;a.b.Y=2", log) == ["a.b.Y"]
    assert srv.missing_overrides("", log) == []


def test_parse_spec_and_apply_fail_closed(capsys):
    assert site.parse_spec("a.b.X=2048; a.c.Y=0.5") == [
        ("a.b", "X", 2048),
        ("a.c", "Y", 0.5),
    ]
    with pytest.raises(ValueError):
        site.parse_spec("nodot=1")
    mod = types.ModuleType("a.b")
    mod.X = 1
    site.apply_overrides(mod, [("a.b", "X", 7), ("other", "Z", 1)])
    assert mod.X == 7
    assert "RECOVER_CONSTS applied a.b.X=7" in capsys.readouterr().err
    with pytest.raises(AttributeError):
        site.apply_overrides(mod, [("a.b", "MISSING", 1)])


def test_summarize_mixed():
    rows = [{"name": "L", "ttft": 90.0}] + [
        {"name": f"S{i}", "ttft": float(i + 1)} for i in range(7)
    ]
    s = mixed.summarize(rows)
    assert s["long_ttft_s"] == 90.0 and s["shorts"] == 7
    assert s["short_ttft_p50_s"] == 4.0 and s["short_ttft_max_s"] == 7.0
    with pytest.raises(ValueError):
        mixed.summarize([{"name": "L", "ttft": 1.0}, {"name": "S0", "ttft": None}])
