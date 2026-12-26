"""The pb2-generic candidate (yunshu-next, detached tree 15ab1a0f) is modelled exactly on yunshu-pb2:
own pin, own tree and venv, same checkpoint and flags, evidence read through the Yunshu entries, and a
small re-run manifest (NEXT_CELLS) whose ids are the yunshu cells of the real run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.support.harness_path import use_harness

ROOT = Path(__file__).resolve().parents[2]
use_harness()

import bench_engines as be  # noqa: E402
import fullcmp_engaged as fe  # noqa: E402
import fullcmp_manifest as fm  # noqa: E402
import fullcmp_provenance as fp  # noqa: E402
import fullcmp_run as frun  # noqa: E402

NEXT = "yunshu-next"


def test_engine_is_pb2_with_its_own_tree():
    n, p = be.ENGINES[NEXT], be.ENGINES["yunshu-pb2"]
    assert n.kind == p.kind == "yunshu"
    assert (n.expected_mode, n.checkpoint, n.drafter) == (
        p.expected_mode,
        p.checkpoint,
        p.drafter,
    )
    assert be.MANIFEST_ENGINES[NEXT] == NEXT
    assert be.manifest_id(NEXT) == NEXT


def test_pin_path_and_fail_closed_ids():
    assert fp.pin_path_for(NEXT) == fp.NEXT_PIN_PATH != fp.PB2_PIN_PATH
    assert fp.census_key_for(NEXT) == "yunshu"
    with pytest.raises(fp.ProvenanceError):
        fp.pin_path_for("yunshu-next2")


def test_pin_is_the_detached_tree_and_the_pb2_tree_is_refused(
    fullcmp_head_pin, tmp_path, monkeypatch
):
    pin = json.loads(fullcmp_head_pin.read_text())
    next_pin = tmp_path / "next.json"
    next_pin.write_text(json.dumps(pin))
    pb2_pin = tmp_path / "pb2.json"
    other = json.loads(json.dumps(pin))
    other["launch"]["harness_env"]["TFB_YUNSHU_SRC"] = str(
        tmp_path / "other" / "python"
    )
    pb2_pin.write_text(json.dumps(other))
    monkeypatch.setattr(fp, "NEXT_PIN_PATH", next_pin)
    monkeypatch.setattr(fp, "PB2_PIN_PATH", pb2_pin)
    assert Path(pin["worktree"]).is_dir()
    env = pin["launch"]["harness_env"]
    got = fp.require_yunshu_pin(
        {
            "TFB_YUNSHU_BIN": env["TFB_YUNSHU_BIN"],
            "TFB_YUNSHU_SRC": env["TFB_YUNSHU_SRC"],
        },
        engine=NEXT,
    )
    assert got["git_sha"] == pin["sha"]
    pb2 = json.loads(fp.PB2_PIN_PATH.read_text())["launch"]["harness_env"]
    with pytest.raises(fp.ProvenanceError):
        fp.require_yunshu_pin(
            {
                "TFB_YUNSHU_BIN": pb2["TFB_YUNSHU_BIN"],
                "TFB_YUNSHU_SRC": pb2["TFB_YUNSHU_SRC"],
            },
            engine=NEXT,
        )


def test_run_pins_and_evidence_alias(fullcmp_head_pin, monkeypatch):
    monkeypatch.setattr(fp, "PB2_PIN_PATH", fullcmp_head_pin)
    monkeypatch.setattr(fp, "NEXT_PIN_PATH", fullcmp_head_pin)
    assert set(frun.yunshu_pins()) == {"yunshu-pb2", "yunshu-next"}
    assert fe.EVIDENCE_ALIAS[NEXT] == "yunshu"


def test_next_cells_are_the_requested_24_unverified_yunshu_cells():
    assert len(fm.NEXT_CELLS) == len(set(fm.NEXT_CELLS)) == 24
    rows = fm.next_cell_rows()
    assert [r["id"] for r in rows] == [t.replace("@", NEXT) for t in fm.NEXT_CELLS]
    assert {r["engine"] for r in rows} == {NEXT} and all(
        r["status"] == fm.UNV and r["reps"] == 2 for r in rows
    )
    # every id is the real run's yunshu cell id with the engine swapped
    yun = {
        r["id"]
        for r in fm.build_rows()[0]
        if r["engine"] == "yunshu" and r["status"] == fm.UNV
    }
    assert {t.replace("@", "yunshu") for t in fm.NEXT_CELLS} <= yun
    assert NEXT in fm.EXTRA_ENGINES
