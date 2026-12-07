"""The doctor's minimum-version check orders versions by PEP 440 (a final release sorts above its own .devN)."""

from yunshu_gateway.diagnostics.common import _vkey
from yunshu_gateway.diagnostics.system import check_versions


def test_final_release_satisfies_its_own_dev_floor():
    assert _vkey("0.32.5") >= _vkey("0.32.5.dev0")
    assert not _vkey("0.32.4") >= _vkey("0.32.5.dev0")


def test_check_versions_accepts_the_final_release_of_a_dev_floor(monkeypatch):
    import yunshu_gateway.diagnostics.system as system

    monkeypatch.setattr(system, "min_versions", lambda: {"mlx": "0.32.5.dev0"})
    checks = check_versions(pkg=lambda name: "0.32.5")
    assert [c.status for c in checks] == ["ok"]
