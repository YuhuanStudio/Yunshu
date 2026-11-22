import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "toolpar_prompts",
    Path(__file__).resolve().parents[2] / "scripts/research/toolpar_prompts.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_twelve_greedy_bodies_with_tools():
    b = mod.bodies()
    assert len(b) == 12 and all(x["temperature"] == 0 and x["tools"] for x in b)


def test_forty_distinct_bodies_can_be_asked_for():
    b = mod.bodies(40)
    assert len(b) == 40 and len({x["messages"][0]["content"] for x in b}) == 40


def test_rate_counts_replies_with_two_or_more_calls():
    two = {"choices": [{"message": {"tool_calls": [{}, {}]}}]}
    one = {"choices": [{"message": {"tool_calls": [{}]}}]}
    out = mod.rate([json.dumps(two), json.dumps(one), json.dumps({"choices": []})])
    assert out == {"prompts": 3, "calls": [2, 1, 0], "parallel": 1}
