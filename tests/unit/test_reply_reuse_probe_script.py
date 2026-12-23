"""CPU check of scripts/research/reply_reuse_probe.py (no server, no model)."""

import importlib.util

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "reply_reuse_probe", harness_path("reply_reuse_probe.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_lost_counts_prompt_and_reply_not_read_from_the_cache():
    first = {"input_tokens": 40, "cache_creation_input_tokens": 60, "output_tokens": 30}
    assert mod.lost(first, {"cache_read_input_tokens": 100, "input_tokens": 50}) == 30


def test_follow_up_sends_the_reply_back_unchanged_and_answers_calls():
    body = mod.request("tool", "auth")
    reply = {"content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]}
    out = mod.follow_up(body, reply)["messages"]
    assert out[1] == {"role": "assistant", "content": reply["content"]}
    assert out[2]["content"][0]["tool_use_id"] == "t"
    text = {"content": [{"type": "text", "text": "x"}]}
    assert isinstance(mod.follow_up(body, text)["messages"][2]["content"], str)
