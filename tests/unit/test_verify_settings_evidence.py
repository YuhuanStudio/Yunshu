"""Every registered setting has an engaged-evidence cell or an allow row with a reason (MS-143)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import settings_evidence as se  # noqa: E402


def test_every_setting_has_a_cell_or_a_reason():
    r = se.unaccounted()
    assert not r["missing"], (
        "settings with no cell and no row in settings_evidence_allow.toml: "
        + ", ".join(r["missing"])
    )
    assert not r["stale"], (
        "allow rows to delete (the setting has a cell now, or is gone): "
        + ", ".join(r["stale"])
    )
    assert not r["empty_reason"], r["empty_reason"]


def test_a_new_setting_without_a_cell_is_reported(monkeypatch):
    reg = dict(se._registry())
    first = next(iter(reg.values()))
    from dataclasses import replace

    reg["YUNSHU_NEW_UNTESTED_FLAG"] = replace(
        first, name="YUNSHU_NEW_UNTESTED_FLAG", category="engine"
    )
    monkeypatch.setattr(se, "_registry", lambda: reg)
    assert se.unaccounted()["missing"] == ["YUNSHU_NEW_UNTESTED_FLAG"]


def test_an_allow_row_for_a_covered_setting_is_stale(monkeypatch):
    name = sorted(se.covered())[0]
    by_name, by_cat = se.load_allow()
    monkeypatch.setattr(se, "load_allow", lambda: ({**by_name, name: "x"}, by_cat))
    assert name in se.unaccounted()["stale"]
