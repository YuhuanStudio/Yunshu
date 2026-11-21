import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "q4r_greedy_check",
    Path(__file__).parents[2] / "scripts/research/q4r_greedy_check.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_check_reply():
    ok = {"choices": [{"message": {"content": "red"}, "finish_reason": "stop"}]}
    assert m.check_reply(ok) == []
    assert m.check_reply(
        {"choices": [{"message": {"content": " "}, "finish_reason": None}]}
    ) == ["empty content and reasoning_content", "no finish_reason"]
    assert "malformed" in m.check_reply({})[0]


def test_log_lines():
    t = "a\nQwen4 PLE hash constants verified (1 layers, 2.0 ms)\nb\n"
    assert m.log_lines(t) == ["Qwen4 PLE hash constants verified (1 layers, 2.0 ms)"]


def test_reasoning_only_reply_counts():
    r = {
        "choices": [
            {
                "message": {"content": "", "reasoning_content": "We need"},
                "finish_reason": "length",
            }
        ]
    }
    assert m.check_reply(r) == []
