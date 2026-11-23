from scripts.research import pytest_peak_rss as plugin


def test_the_peak_grows_only_forward():
    saved = (list(plugin._PEAK), plugin._LAST[0])
    plugin._PEAK.clear()
    plugin._LAST[0] = 0
    try:
        for mb in (100, 100, 250):
            plugin.note(mb, "t::a")
        assert plugin._PEAK == [(100, "t::a"), (150, "t::a")]
    finally:  # the plugin may be live in this very run
        plugin._PEAK[:] = saved[0]
        plugin._LAST[0] = saved[1]
