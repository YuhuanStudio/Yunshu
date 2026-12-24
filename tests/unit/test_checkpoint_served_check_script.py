"""The judgements of scripts/research/checkpoint_served_check.py."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/checkpoint_served_check.py"
spec = importlib.util.spec_from_file_location("checkpoint_served_check", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def _reply(content=None, calls=None, cached=0):
    return {
        "choices": [{"message": {"content": content, "tool_calls": calls}}],
        "usage": {"prompt_tokens_details": {"cached_tokens": cached}},
    }


def test_each_check_needs_its_own_evidence():
    assert script.judge("picture", _reply("Red."))[0]
    assert not script.judge("picture", _reply("Blue."))[0]
    call = [{"function": {"arguments": '{"path": "notes.txt"}'}}]
    assert script.judge("tools", _reply(calls=call))[0]
    assert not script.judge("tools", _reply("I will read it."))[0]
    assert script.judge("prefix", _reply("x", cached=900))[0]
    assert not script.judge("prefix", _reply("x"))[0]


def test_the_picture_is_a_png():
    assert script.red_png(4).startswith(b"\x89PNG")
