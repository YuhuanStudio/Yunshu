import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[2] / "scripts/research/omlx_gap_bench.py"
_s = importlib.util.spec_from_file_location("omlx_gap_bench", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_decode_tps_counts_tokens_after_the_first():
    assert m.decode_tps(1.0, 3.0, 101) == pytest.approx(50.0)


def test_degenerate_stream_raises():
    with pytest.raises(ValueError):
        m.decode_tps(1.0, 1.0, 10)
    with pytest.raises(ValueError):
        m.decode_tps(1.0, 2.0, 1)


def test_aggregate_uses_the_union_window():
    rows = [(0.0, 2.0, 101), (1.0, 3.0, 101)]
    assert m.aggregate_tps(rows) == pytest.approx(200 / 3.0)


def test_omlx_settings_modes():
    assert m.omlx_settings("x", "off", None)["models"]["x"]["dflash_enabled"] is False
    assert m.omlx_settings("x", "mtp", None)["models"]["x"]["mtp_enabled"] is True
    s = m.omlx_settings("x", "dflash", "/d")["models"]["x"]
    assert s["dflash_enabled"] and s["dflash_draft_model"] == "/d"
    with pytest.raises(ValueError):
        m.omlx_settings("x", "dflash", None)
