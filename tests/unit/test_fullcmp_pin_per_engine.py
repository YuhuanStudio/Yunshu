"""Per-engine Yunshu pins: dev0 ('yunshu' / 'yunshu-main') and the Phase B preview ('yunshu-pb2').
A cell validates against its own engine's pin only. Pure: reads the pin files, no GPU, no server.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.support.harness_path import use_harness

ROOT = Path(__file__).resolve().parents[2]
use_harness()

import fullcmp_provenance as fp  # noqa: E402
import fullcmp_run as frun  # noqa: E402


@pytest.fixture(autouse=True)
def local_pins(fullcmp_head_pin, tmp_path, monkeypatch):
    import fullcmp_checkout as checkout

    base = json.loads(fullcmp_head_pin.read_text())
    with checkout.Checkouts(ROOT, tmp_path) as trees:
        second_tree = trees.checkout(base["sha"])
        preview = json.loads(json.dumps(base))
        preview["worktree"] = str(second_tree)
        preview["launch"]["harness_env"]["TFB_YUNSHU_SRC"] = str(second_tree / "python")
        preview["launch"]["harness_env"]["PYTHONPATH"] = str(second_tree / "python")
        first = tmp_path / "dev0.json"
        second = tmp_path / "pb2.json"
        base["_pin_path"] = str(first)
        preview["_pin_path"] = str(second)
        first.write_text(json.dumps(base))
        second.write_text(json.dumps(preview))
        monkeypatch.setattr(fp, "PIN_PATH", first)
        monkeypatch.setattr(fp, "PB2_PIN_PATH", second)
        yield


def _dev0_pin():
    return json.loads(fp.PIN_PATH.read_text())


def test_default_and_dev0_ids_resolve_to_the_dev0_pin():
    assert fp.pin_path_for() == fp.PIN_PATH
    assert fp.pin_path_for("yunshu") == fp.PIN_PATH
    assert fp.pin_path_for("yunshu-main") == fp.PIN_PATH


def test_phase_b_preview_has_its_own_pin():
    assert fp.pin_path_for("yunshu-pb2") == fp.PB2_PIN_PATH
    assert fp.PB2_PIN_PATH != fp.PIN_PATH


def test_unknown_yunshu_like_engine_fails_closed():
    with pytest.raises(fp.ProvenanceError):
        fp.pin_path_for("yunshu-pb9")


def test_pb2_cell_validates_against_the_pb2_tree_and_venv():
    pin = json.loads(fp.PB2_PIN_PATH.read_text())
    env = {
        "TFB_YUNSHU_BIN": pin["launch"]["harness_env"]["TFB_YUNSHU_BIN"],
        "TFB_YUNSHU_SRC": pin["launch"]["harness_env"]["TFB_YUNSHU_SRC"],
    }
    got = fp.require_yunshu_pin(env, engine="yunshu-pb2")
    assert got["engine"] == "yunshu-pb2"
    assert got["git_sha"] == pin["sha"]


def test_dev0_tree_is_refused_for_the_pb2_engine():
    dev0 = _dev0_pin()
    env = {
        "TFB_YUNSHU_BIN": dev0["launch"]["harness_env"]["TFB_YUNSHU_BIN"],
        "TFB_YUNSHU_SRC": dev0["launch"]["harness_env"]["TFB_YUNSHU_SRC"],
    }
    with pytest.raises(fp.ProvenanceError):
        fp.require_yunshu_pin(env, engine="yunshu-pb2")


def test_dev0_cell_still_validates_against_dev0():
    dev0 = _dev0_pin()
    env = {
        "TFB_YUNSHU_BIN": dev0["launch"]["harness_env"]["TFB_YUNSHU_BIN"],
        "TFB_YUNSHU_SRC": dev0["launch"]["harness_env"]["TFB_YUNSHU_SRC"],
    }
    got = fp.require_yunshu_pin(env)
    assert got["engine"] == "yunshu" and got["git_sha"] == dev0["sha"]


def test_engine_pin_routes_the_env_per_engine():
    dev0 = _dev0_pin()
    assert frun.engine_pin("yunshu", dev0) is dev0
    pb2 = frun.engine_pin("yunshu-pb2", dev0)
    assert pb2["worktree"] != dev0["worktree"]
    assert pb2["launch"]["harness_env"]["TFB_YUNSHU_SRC"] == str(
        Path(pb2["worktree"]) / "python"
    )


def test_cell_env_carries_the_engines_own_tree():
    dev0 = _dev0_pin()
    dev0_env = frun.cell_env("yunshu", dev0, group="g")
    pb2_env = frun.cell_env("yunshu-pb2", dev0, group="g")
    assert any(
        x.startswith("TFB_YUNSHU_SRC=") and dev0["worktree"] in x for x in dev0_env
    )
    pb2_tree = json.loads(fp.PB2_PIN_PATH.read_text())["worktree"]
    assert any(x.startswith("TFB_YUNSHU_SRC=") and pb2_tree in x for x in pb2_env)
    assert not any(pb2_tree in x for x in dev0_env)
