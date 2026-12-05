"""Every cell that builds a prompt must fit the model window at plan time, judged by the composed length (history + new turn + generation + margin):
ab_speed_decode_long asked Gemma-4 for a 131072-token prompt (12 jobs, 130 GPU-min) and a speed_long follow-up of 131102 tokens died on infrastructure again."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import abrun  # noqa: E402


def cfg(tmp_path, window, nested=True):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"text_config": {"max_position_embeddings": window}}
            if nested
            else {"max_position_embeddings": window}
        )
    )
    return tmp_path


def test_a_131072_window_drops_the_128k_prompt_but_keeps_32k(tmp_path):
    out = abrun.window_overrides(cfg(tmp_path, 131072), ["ab_speed_decode_long"])
    assert [p["name"] for p in out["ab_speed_decode_long"]["prompts"]] == ["c32k"]


@pytest.mark.parametrize("cell", ["ab_speed_ttft_long", "ab_speed_followup_long"])
def test_the_tokens_list_cells_drop_the_128k_target_on_a_128k_window(tmp_path, cell):
    """Cold TTFT and the follow-up (history = prompt + first reply + the new turn) carry a ``tokens`` list: 131072 of them cannot fit a 131072 window."""
    out = abrun.window_overrides(cfg(tmp_path, 131072), [cell])
    assert out[cell] == {"tokens": [32768]}


def test_a_ctx_override_is_judged_after_it_is_applied(tmp_path):
    """`--ctx 1024,131072` rewrites the long cells' sizes; the window check runs on the rewritten list."""
    ctx = abrun.round_cell_overrides("1024,65536,131072")
    out = abrun.window_overrides(
        cfg(tmp_path, 131072), ["ab_speed_ttft_long", "ab_speed_followup_long"], ctx
    )
    assert out["ab_speed_ttft_long"]["tokens"] == [1024, 65536] and out[
        "ab_speed_followup_long"
    ]["tokens"] == [1024, 65536]


def test_the_followup_needs_room_for_its_reply_and_new_turn_the_ttft_cell_does_not(
    tmp_path,
):
    """A size that fits as a cold TTFT prompt (generation 8) can still be too long as a follow-up (160 reply + 160 answer + turn)."""
    # fits a cold TTFT of 32768, not a follow-up of 32768
    window = 32768 + 8 + abrun.WINDOW_MARGIN + 20
    cfg(tmp_path, window)
    only = {"tokens": [32768]}
    assert (
        abrun.window_overrides(
            tmp_path, ["ab_speed_ttft_long"], {"ab_speed_ttft_long": only}
        )
        == {}
    )
    # the smallest is kept
    assert abrun.window_overrides(
        tmp_path, ["ab_speed_followup_long"], {"ab_speed_followup_long": only}
    )["ab_speed_followup_long"] == {"tokens": [32768]}


def test_a_facts_list_is_converted_by_the_larger_tokens_per_fact(tmp_path):
    """ab_needle asks for 2300 and 9200 facts (52900 / 211600 tokens at 23 per fact): a 131072 window keeps 2300, a 40000 window keeps the smallest."""
    out = abrun.window_overrides(cfg(tmp_path, 131072), ["ab_needle"])
    assert out["ab_needle"] == {"facts": [2300]}
    assert abrun.window_overrides(
        cfg(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, 40_000),
        ["ab_needle"],
    )["ab_needle"] == {"facts": [2300]}


def test_a_262144_window_keeps_everything_and_an_unreadable_config_changes_nothing(
    tmp_path,
):
    assert (
        abrun.window_overrides(
            cfg(tmp_path, 262144, nested=False),
            ["ab_speed_decode_long", "ab_speed_ttft_long", "ab_speed_followup_long"],
        )
        == {}
    )
    empty = tmp_path / "none"
    empty.mkdir()
    assert abrun.window_overrides(empty, ["ab_speed_decode_long"]) == {}
    assert abrun.window_overrides(cfg(tmp_path, 4096), ["ab_smoke"]) == {}


def test_the_shortest_size_is_kept_even_when_nothing_fits(tmp_path):
    out = abrun.window_overrides(cfg(tmp_path, 33000), ["ab_speed_decode_long"])
    assert [p["name"] for p in out["ab_speed_decode_long"]["prompts"]] == ["c32k"]


def test_the_paired_speed_sizes_are_fitted_to_the_window_too():
    """ttft_cold / ttft_warm / ttft_prefix / decode_ctx use the `--ctx` sizes: 131072 on a 131072-token model is dropped at plan time and listed."""
    from yunshu_verify import pairedspeed as ps

    assert ps.fit_sizes([1024, 8192, 32768, 131072], 131072) == (
        [1024, 8192, 32768],
        [131072],
    )
    assert ps.fit_sizes([1024, 131072], 262144) == ([1024, 131072], [])
    assert ps.fit_sizes([131072], 65536) == ([131072], []), "the smallest size is kept"
    assert ps.fit_sizes([1024, 131072], None) == ([1024, 131072], [])
