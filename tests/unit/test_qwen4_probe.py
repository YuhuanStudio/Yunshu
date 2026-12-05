import importlib.util
from pathlib import Path
from types import SimpleNamespace


def _load():
    spec = importlib.util.spec_from_file_location(
        "qwen4_probe",
        Path(__file__).parents[2] / "scripts" / "research" / "qwen4_probe.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summarize_reads_calls_reasoning_and_content():
    msg = SimpleNamespace(
        model_dump=lambda: {
            "content": None,
            "reasoning_content": "think",
            "tool_calls": [
                {"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
                {"function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}},
            ],
        }
    )
    got = _load().summarize(msg, "tool_calls")
    assert (
        got["n_calls"] == 2
        and got["reasoning"] == "think"
        and got["finish"] == "tool_calls"
    )
    assert got["calls"][1]["arguments"] == '{"city": "Tokyo"}'


def test_cases_cover_thinking_on_and_off():
    names = [n for n, _ in _load().CASES]
    assert "auto_thinking_default" in names and "auto_thinking_off" in names
