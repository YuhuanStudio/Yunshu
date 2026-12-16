"""The quality gate's SSD cell home lands on a volume with room above the APC disk reserve."""

from __future__ import annotations

import shutil
import sys
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from kldcap import qrun  # noqa: E402

Usage = namedtuple("Usage", "total used free")
GiB = 2**30


def _volumes(monkeypatch, table: dict[str, int]) -> None:
    def usage(path):
        for prefix, free in table.items():
            if str(path).startswith(prefix):
                return Usage(1000 * GiB, 0, free)
        return Usage(1000 * GiB, 0, 1000 * GiB)

    monkeypatch.setattr(shutil, "disk_usage", usage)


def test_a_full_out_volume_falls_back_to_the_build_root(tmp_path, monkeypatch):
    full, build = tmp_path / "full", tmp_path / "build"
    full.mkdir()
    build.mkdir()
    monkeypatch.delenv("QG_HOME_ROOT", raising=False)
    monkeypatch.setenv("YV_BUILD_ROOT", str(build))
    # out's volume: 75 GiB free under a 100 GiB reserve (the 12-16 Micron case)
    _volumes(monkeypatch, {str(full): 75 * GiB, str(build): 300 * GiB})
    assert qrun._home_root(full / "cell") == build / "qg-homes"


def test_the_explicit_root_wins_when_it_has_room(tmp_path, monkeypatch):
    mine = tmp_path / "mine"
    mine.mkdir()
    monkeypatch.setenv("QG_HOME_ROOT", str(mine))
    _volumes(monkeypatch, {str(mine): 400 * GiB})
    assert qrun._home_root(tmp_path / "out") == mine


def test_no_root_with_room_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("QG_HOME_ROOT", raising=False)
    monkeypatch.setenv("YV_BUILD_ROOT", str(tmp_path / "build"))
    _volumes(monkeypatch, {"/": 50 * GiB})
    with pytest.raises(SystemExit, match="no volume has room"):
        qrun._home_root(tmp_path / "out")
