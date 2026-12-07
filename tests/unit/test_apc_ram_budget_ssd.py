"""The auto APC RAM budget stays a 1 GiB hot tier while the SSD tier can spill, and returns to the larger
ceiling when it cannot, so a long agent session's checkpoint is kept instead of dropped."""

from pathlib import Path
from types import SimpleNamespace

from yunshu_engine import apc_manager
from yunshu_engine.apc_manager import auto_memory_gb

GIB = 1 << 30


def test_hot_tier_with_ssd_and_larger_ceiling_without():
    total, weights = 128 * GIB, 20 * GIB
    assert auto_memory_gb(total, weights) == 1.0
    assert auto_memory_gb(total, weights, ssd_tier=False) == 32.0


def test_small_machine_without_ssd_still_respects_its_share():
    assert auto_memory_gb(16 * GIB, 4 * GIB, ssd_tier=False) == 4.0


def test_ssd_room_check_follows_the_reserve(monkeypatch, tmp_path):
    from yunshu_engine import paths
    from yunshu_engine.apc import disk_budget
    from yunshu_engine.engine import Engine

    monkeypatch.setattr(paths, "apc_dir", lambda: tmp_path / "apc")
    probe = Engine.__new__(Engine)

    def usage(free_gib, total_gib=932):
        return lambda p: SimpleNamespace(
            free=free_gib * GIB, total=total_gib * GIB, used=0
        )

    monkeypatch.setattr(
        disk_budget, "disk_usage", usage(28)
    )  # the 12-07 P5Plus: 28 GiB free, 93 GiB reserve
    monkeypatch.setattr(
        disk_budget,
        "reserve_bytes",
        lambda p, pct, mn: max(int(932 * GIB * pct / 100), mn),
    )
    assert Engine._apc_ssd_room_ok(probe) is False
    monkeypatch.setattr(disk_budget, "disk_usage", usage(200))
    assert Engine._apc_ssd_room_ok(probe) is True
    monkeypatch.setattr(paths, "apc_dir", lambda: None)
    assert Engine._apc_ssd_room_ok(probe) is False
    assert apc_manager._SSD_MIN_ROOM_GIB == 8.0
    assert isinstance(tmp_path, Path)
