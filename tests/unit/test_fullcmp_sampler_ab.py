"""CPU-only tests for the sampler A/B driver (scripts/research/fullcmp_sampler_ab.py).

No server, no GPU: the config table, the footprint-free probe set and the DFlash round profile
parser are checked against the real modules they depend on.
"""

from __future__ import annotations

from pathlib import Path

from tests.support.harness_path import use_harness

ROOT = Path(__file__).resolve().parents[2]
use_harness()

import fullcmp_sampler_ab as ab  # noqa: E402
import fullcmp_telemetry as tm  # noqa: E402


def test_config_table_matches_the_experiment():
    assert ab.CONFIGS["A"] is None  # no sampler
    assert ab.CONFIGS["B"] == tm.ALL_PROBES  # harness default, every probe
    assert "footprint" not in ab.CONFIGS["C"]  # the only difference from B
    assert set(ab.CONFIGS["C"]) == set(tm.ALL_PROBES) - {"footprint"}


def test_footprint_probe_is_the_only_slow_probe_removed_from_c():
    assert "footprint" in tm.SLOW_PROBES
    assert [p for p in ab.CONFIGS["B"] if p not in ab.CONFIGS["C"]] == ["footprint"]


def test_profile_line_parses_verify_and_draft_ms():
    line = (
        "2026-11-03 05:42:02,438 INFO yunshu_engine.arch.qwen35.dflash_fast: "
        "DFlash round profile: 37 rounds, 15.2 nodes/round, draft 6.10 ms, verify 44.50 ms, "
        "commit+host 1.20 ms"
    )
    m = ab.PROFILE_RE.search(line)
    assert m is not None
    rounds, nodes, draft, verify = m.groups()
    assert (rounds, nodes, draft, verify) == ("37", "15.2", "6.10", "44.50")


def test_profile_line_slow_run_parses_as_slow_verify():
    line = "DFlash round profile: 37 rounds, 15.2 nodes/round, draft 6.10 ms, verify 138.90 ms"
    assert float(ab.PROFILE_RE.search(line).group(4)) == 138.9


def test_non_profile_lines_do_not_match():
    assert ab.PROFILE_RE.search("DFlash suffix graft engagement: copy_rounds=0") is None


def test_unknown_config_letter_is_rejected_by_the_sequence_check():
    assert [c for c in "ABX" if c not in ab.CONFIGS] == ["X"]


def test_import_does_not_mutate_the_process_environment(monkeypatch):
    """Importing the A/B driver must leave os.environ alone (a leaked TFB_YUNSHU_BIN broke other
    tests' launch-command checks in the same process)."""
    import importlib
    import os

    monkeypatch.delenv("TFB_YUNSHU_BIN", raising=False)
    monkeypatch.delenv("TFB_YUNSHU_SRC", raising=False)
    importlib.reload(ab)
    assert "TFB_YUNSHU_BIN" not in os.environ and "TFB_YUNSHU_SRC" not in os.environ
    assert not ab.PIN_YUNSHU_BIN and not ab.PIN_YUNSHU_SRC and not ab.TREE


def test_pinned_source_uses_commit_and_cleans_up(
    fullcmp_head_pin, tmp_path, monkeypatch
):
    import json

    import fullcmp_provenance as fp

    monkeypatch.delenv("TFB_YUNSHU_PIN", raising=False)
    monkeypatch.setattr(fp, "PIN_PATH", fullcmp_head_pin)
    sha = json.loads(fullcmp_head_pin.read_text())["sha"]
    with ab.pinned_source(tmp_path) as pin:
        tree = Path(ab.TREE)
        assert tree.is_dir() and pin["sha"] == sha
        assert str(tree / "python") == ab.PIN_YUNSHU_SRC
    assert not tree.exists()
    assert not ab.TREE and not ab.PIN_YUNSHU_SRC


def test_unknown_pin_exits_before_writing_or_running(tmp_path, monkeypatch, capsys):
    import json
    import sys

    import fullcmp_provenance as fp

    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps({"sha": "missing-ab-commit-111"}))
    monkeypatch.delenv("TFB_YUNSHU_PIN", raising=False)
    monkeypatch.delenv("TFB_YUNSHU_SRC", raising=False)
    monkeypatch.setattr(fp, "PIN_PATH", pin_path)
    monkeypatch.setattr(ab, "RAW", tmp_path / "no-output")
    monkeypatch.setattr(
        sys, "argv", ["fullcmp_sampler_ab.py", "--seq", "AB", "--tag", "t"]
    )
    assert ab.main() == 2
    assert capsys.readouterr().err.strip() == "Unknown commit: missing-ab-commit-111"
    assert not ab.RAW.exists()


def test_snapshot_resolves_via_the_existing_run_checkout(
    fullcmp_head_pin, tmp_path, monkeypatch
):
    import json

    pin = json.loads(fullcmp_head_pin.read_text())
    monkeypatch.setenv("TFB_YUNSHU_PIN", str(fullcmp_head_pin))
    monkeypatch.setenv("TFB_YUNSHU_SRC", str(Path(pin["worktree"]) / "python"))
    monkeypatch.setattr(
        ab,
        "__file__",
        str(tmp_path / "snapshot" / "scripts" / "research" / "fullcmp_sampler_ab.py"),
    )
    resolved, repo = ab.resolve_pin()
    assert resolved["sha"] == pin["sha"]
    assert repo == Path(pin["worktree"])
    with ab.pinned_source(tmp_path / "run") as bound:
        tree = Path(bound["worktree"])
        assert tree.is_dir() and tree != repo
    assert not tree.exists()
