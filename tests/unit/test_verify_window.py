"""A sized-prompt cell must fit the model's window: ab_speed_decode_long asked a 131072-token model for a 131072-token prompt (12 jobs, 130 GPU-min, 3 days)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import abrun  # noqa: E402


def cfg(tmp_path, window, nested=True):
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": window}} if nested else {"max_position_embeddings": window}))
    return tmp_path


def test_a_131072_window_drops_the_128k_prompt_but_keeps_32k(tmp_path):
    out = abrun.window_overrides(cfg(tmp_path, 131072), ["ab_speed_decode_long"])
    assert [p["name"] for p in out["ab_speed_decode_long"]["prompts"]] == ["c32k"]


def test_a_262144_window_keeps_both_and_reports_no_override(tmp_path):
    assert abrun.window_overrides(cfg(tmp_path, 262144, nested=False), ["ab_speed_decode_long"]) == {}


def test_an_unreadable_config_or_a_cell_without_sized_prompts_changes_nothing(tmp_path):
    assert abrun.window_overrides(tmp_path, ["ab_speed_decode_long"]) == {}
    assert abrun.window_overrides(cfg(tmp_path, 4096), ["ab_smoke"]) == {}


def test_the_margin_is_kept_for_the_generation_and_the_template(tmp_path):
    # 32768 + 2048 + 512 > 33000: even the shortest prompt does not fit; the cell keeps it (its own error at run time), never an empty list
    out = abrun.window_overrides(cfg(tmp_path, 33000), ["ab_speed_decode_long"])
    assert [p["name"] for p in out["ab_speed_decode_long"]["prompts"]] == ["c32k"]
