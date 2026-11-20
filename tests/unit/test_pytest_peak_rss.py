from scripts.research import pytest_peak_rss as plugin


def test_the_peak_grows_only_forward(monkeypatch):
    plugin._PEAK.clear()
    plugin._LAST[0] = 0
    vals = iter([100, 100, 250])
    monkeypatch.setattr(plugin, "_maxrss_mb", lambda: next(vals))

    class Item:
        nodeid = "t::a"

    for _ in range(3):
        plugin.pytest_runtest_teardown(Item)
    assert plugin._PEAK == [(100, "t::a"), (150, "t::a")]
