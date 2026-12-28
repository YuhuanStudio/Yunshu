"""fullcmp_run --priority: a background re-run goes in at -1 (the refactor gates keep the GPU); a typo never reaches the queue."""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
from fullcmp_pin_io import stub_pin_io  # noqa: E402

from tests.support.harness_path import use_harness

ROOT = Path(__file__).resolve().parents[2]
use_harness()

import fullcmp_run as fr  # noqa: E402


@pytest.fixture(autouse=True)
def _pin_io(monkeypatch):
    stub_pin_io(monkeypatch)
    monkeypatch.setattr(fr, "PRIORITY", "1")


def test_a_non_numeric_priority_is_refused_before_anything_is_planned(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(fr, "refuse_real_queue", lambda env: None)
    monkeypatch.setattr(fr, "PIN_PATH", tmp_path / "no-installation-pin.json")
    m = tmp_path / "m.jsonl"
    m.write_text("")
    with pytest.raises(ValueError):
        fr.main(
            ["--batch", "B1", "--manifest", str(m), "--dry-run", "--priority", "high"]
        )
    assert fr.PRIORITY == "1"


def test_the_priority_option_sets_the_priority_of_every_submitted_job(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(fr, "refuse_real_queue", lambda env: None)
    monkeypatch.setattr(fr, "PIN_PATH", tmp_path / "no-installation-pin.json")
    m = tmp_path / "m.jsonl"
    m.write_text("")
    # an empty manifest may stop later; the priority is set before planning
    with contextlib.suppress(Exception):
        fr.main(
            ["--batch", "B1", "--manifest", str(m), "--dry-run", "--priority", "-1"]
        )
    assert fr.PRIORITY == "-1"
