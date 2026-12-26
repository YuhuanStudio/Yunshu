import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "pic_chat_arrives",
    Path(__file__).parents[2] / "scripts/research/pic_chat_arrives.py",
)
arrives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arrives)


def test_median_and_worst_over_the_chats():
    rows = [
        {"first_token_ms": 100, "longest_stop_ms": 20},
        {"first_token_ms": 300, "longest_stop_ms": 40},
        {"first_token_ms": 200, "longest_stop_ms": 90},
    ]
    assert arrives.summary(rows) == {
        "first_token_ms": {"median": 200, "worst": 300},
        "longest_stop_ms": {"median": 40, "worst": 90},
    }
