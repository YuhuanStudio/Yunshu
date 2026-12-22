"""The pure parts of the SPEC-90 GPU cell (scripts/research/media_prefix_cells.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).parents[2] / "scripts" / "research" / "media_prefix_cells.py"
_spec = importlib.util.spec_from_file_location("media_prefix_cells", _PATH)
cells = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cells)


def _turn(cached, tokens=("a",), logprobs=(-0.1,), prompt=1000):
    return {
        "cached": cached,
        "prompt": prompt,
        "tokens": list(tokens),
        "logprobs": list(logprobs),
    }


def _image(turn):
    return f"data:image/png;base64,{'QUJD'[turn % 4]}Q=="


def test_the_cell_passes_only_on_cold_equal_tokens_and_reuse():
    warm, cold = [_turn(0), _turn(100)], [_turn(0), _turn(0)]
    assert cells.compare(warm, cold, 0.05, True) == []
    assert cells.compare([_turn(0), _turn(0)], cold, 0.05, True)
    assert cells.compare([_turn(0), _turn(9, ("b",))], cold, 0.05, False)
    assert cells.compare([_turn(0), _turn(9, logprobs=(-0.5,))], cold, 0.05, False)
    assert cells.compare([_turn(0, ())], [_turn(0, ())], 0.05, False) == [
        "turn 0: no tokens"
    ]
    assert cells.compare([_turn(0)], [_turn(5)], 0.05, False)


def test_reuse_means_the_turn_before_was_really_restored():
    cold = [_turn(0), _turn(0), _turn(0)]
    warm = [_turn(0, prompt=1000), _turn(1, prompt=1700), _turn(872, prompt=2400)]
    # turn 2 must reach turn 1's prompt minus its growth (700) and the slack
    assert cells.compare(warm, cold, 0.05, True) == []
    short = [*warm[:2], _turn(500, prompt=2400)]
    assert cells.compare(short, cold, 0.05, True) == [
        "turn 2: restored 500 tokens, turn 1 should have left at least 872"
    ]
    # after a text-only first turn the first image turn keeps nearly all of it
    assert cells.compare(warm, cold, 0.05, True, text_first=True) == [
        "turn 1: restored 1 tokens, turn 0 should have left at least 872"
    ]


def test_each_turn_extends_the_one_before_it():
    for text_first in (False, True):
        prompts = cells.conversation(4, text_first, image=_image)
        assert len(prompts) == 4
        for before, after in zip(prompts, prompts[1:], strict=False):
            assert after[: len(before)] == before
        images = [
            sum(
                part["type"] == "image_url"
                for m in p
                if isinstance(m["content"], list)
                for part in m["content"]
            )
            for p in prompts
        ]
        assert images == ([0, 1, 2, 3] if text_first else [1, 2, 3, 4])
    roles = [m["role"] for m in cells.conversation(3, True, image=_image)[-1]]
    assert roles == ["system", "user", "assistant", "user", "assistant", "tool", "user"]


def test_the_messages_form_marks_the_system_text_and_the_last_two_user_turns():
    system, messages = cells.to_anthropic(
        cells.conversation(3, False, image=_image)[-1]
    )
    cells.mark(system, messages)
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    marked = [
        i
        for i, m in enumerate(messages)
        if any("cache_control" in b for b in m["content"])
    ]
    assert marked == [2, 4] and "cache_control" in system[0]
    assert [b["type"] for b in messages[2]["content"]] == [
        "tool_result",
        "image",
        "text",
    ]


def test_the_messages_api_form_reaches_the_engine_with_its_cache_plan():
    import pytest

    pytest.importorskip("mlx.core")
    prompt = cells.conversation(3, False, image=_image)[-1]
    messages, plan = cells.messages_api(prompt)
    assert plan["markers"] and len(plan["write_markers"]) == 3
    assert not any("YUNSHUCACHE" in str(m) for m in messages)
    assert [m["role"] for m in messages][:2] == ["system", "user"]
    assert sum("image_url" in str(m) for m in messages) == 3
