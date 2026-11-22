import importlib.util
import json
import pathlib

root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "stock_chat_greedy", root / "scripts/research/stock_chat_greedy.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_count_calls_counts_markers():
    assert m.count_calls("<tool_call>a</tool_call><tool_call>b</tool_call>") == 2
    assert m.count_calls("plain") == 0


def test_the_parallel_request_file_has_two_tools_and_one_user_turn():
    d = json.loads((root / "scripts/research/data_tool_parallel.json").read_text())
    assert [t["function"]["name"] for t in d["tools"]] == ["get_weather", "get_time"]
    assert len(d["messages"]) == 1
