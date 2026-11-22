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


def test_thinking_closed_needs_the_close_tag():
    assert m.thinking_closed("a</think>\n\n42")
    assert not m.thinking_closed("Thinking Process: ...")


def test_top2_margin_is_the_lead_over_the_runner_up():
    i, lead = m.top2_margin([-3.0, -0.5, -0.75])
    assert i == 1 and abs(lead - 0.25) < 1e-9


def test_stock_needle_scores_the_ledger_volume():
    spec2 = importlib.util.spec_from_file_location(
        "stock_needle", root / "scripts/research/stock_needle.py"
    )
    n = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(n)
    assert n.correct(767, "The volume is 5372.") and not n.correct(767, "5373")
