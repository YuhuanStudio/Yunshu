"""Plain replies for all 65 inventoried templates, without weight files.

The fixture contains actual rendered suffixes for default/on/off, on a user
turn and immediately after a tool result. Source hashes permit reproduction;
only the template's rendered state decides whether a thought has begun.
"""

import json
from pathlib import Path

import pytest

from tests.support.reasoning_engine import runner_events, split_events
from yunshu_engine.reasoning_parser import get_reasoning_parser

RECORDS = json.loads(
    (Path(__file__).parents[1] / "fixtures/reasoning_prompt_states.json").read_text()
)
CASES = [
    pytest.param(
        record, prompt, id=f"{record['id']}-{prompt['mode']}-tool{prompt['after_tool']}"
    )
    for record in RECORDS
    for prompt in record["prompts"]
    if "tail" in prompt
]


@pytest.mark.parametrize("record,prompt", CASES)
def test_plain_reply_obeys_the_rendered_prompt_at_every_utf8_cut(record, prompt):
    raw = "Hello there 思考😀".encode()
    model = record["source"]
    enabled = {"default": None, "on": True, "off": False}[prompt["mode"]]
    expected = (raw.decode(), "") if prompt["preopened"] else ("", raw.decode())
    kwargs = dict(
        model=model,
        opening=record["opening"],
        closing=record["closing"],
        channel=record["opening"] == "<|channel>",
        frame=record["frame"],
        enable_thinking=enabled,
        tools=prompt["after_tool"],
        prompt_text=prompt["tail"],
    )
    assert split_events(runner_events([raw], **kwargs)) == expected
    for cut in range(len(raw) + 1):
        assert (
            split_events(runner_events([raw[:cut], raw[cut:]], **kwargs)) == expected
        ), cut
    whole = get_reasoning_parser(model).parse(
        raw.decode(), prompt_opens_think=prompt["preopened"]
    )
    assert (whole.reasoning or "", whole.content) == expected


def test_v31_chat_mode_after_tool_retains_the_whole_plain_answer():
    record = next(r for r in RECORDS if r["id"] == 36)
    prompt = next(
        p for p in record["prompts"] if p["after_tool"] and p["mode"] == "off"
    )
    assert "</think>" in prompt["tail"]
    assert prompt["tail"].endswith("<｜tool▁output▁end｜>")
    assert prompt["preopened"] is False
    text = "Hello there 思考😀"
    assert split_events(
        runner_events(
            [text],
            model="DeepSeek-V3.1",
            opening="<think>",
            closing="</think>",
            channel=False,
            enable_thinking=None,
            prompt_text=prompt["tail"],
            tools=True,
        )
    ) == ("", text)


def test_inventory_covers_all_templates_and_records_explicit_render_rejections():
    assert len(RECORDS) == 65
    for record in RECORDS:
        assert {(p["mode"], p["after_tool"]) for p in record["prompts"]} == {
            (mode, tool) for mode in ("default", "on", "off") for tool in (False, True)
        }
        for prompt in record["prompts"]:
            if "error" in prompt:
                # This checkpoint explicitly refuses thinking-off. It has no
                # off-mode prompt or reply to split; preserve that rejection.
                assert record["id"] == 23 and prompt["mode"] == "off"
                assert "Disabling thinking is not supported" in prompt["error"]
