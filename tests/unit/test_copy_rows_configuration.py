"""The Qwen3.5 copy-rows configuration follows the setting and the certified backend (copy windows themselves are
tests/unit/test_copy_draft_block.py)."""

import pytest

from yunshu_engine.arch.qwen35 import spec_install


@pytest.mark.parametrize(
    "rows,invariant,lanes,expected,enabled",
    [
        (0, True, True, 0, False),
        (16, True, True, 16, True),
        (100, True, True, 32, True),
        (16, False, False, 8, False),
        (16, True, False, 8, False),
    ],
)
def test_configuration_honors_copy_setting_and_certified_backend(
    monkeypatch, rows, invariant, lanes, expected, enabled
):
    from yunshu_engine.arch.qwen35 import mtp_lane

    monkeypatch.setitem(mtp_lane._STATE, "copy_rows", 16)
    monkeypatch.setattr(mtp_lane, "verify_max_rows", lambda wide, lm: 32 if wide else 8)
    assert spec_install.configure_copy(
        object(), rows, invariant=invariant, lane_projections=lanes
    ) == (expected, enabled)
    assert mtp_lane._STATE["copy_rows"] == expected


def test_configuration_is_off_on_eight_row_geometry(monkeypatch):
    from yunshu_engine.arch.qwen35 import mtp_lane

    monkeypatch.setitem(mtp_lane._STATE, "copy_rows", 16)
    monkeypatch.setattr(mtp_lane, "verify_max_rows", lambda *args: 8)
    assert spec_install.configure_copy(
        object(), 16, invariant=True, lane_projections=True
    ) == (8, False)
