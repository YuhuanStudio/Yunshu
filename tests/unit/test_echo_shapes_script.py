"""CPU check of the classification in scripts/research/agent_compat/echo_shapes.py (no agent is run)."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/agent_compat/echo_shapes.py"
spec = importlib.util.spec_from_file_location("echo_shapes", PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_classes():
    assert mod.change(mod.TEXT, mod.TEXT) == "identical"
    assert mod.change(mod.TEXT, mod.TEXT.strip()) == "outer blank space trimmed"
    assert mod.change(mod.TEXT, None) == "dropped"
    sent = mod.ARGS["claude"]
    assert mod.arguments_change(sent, sent) == "identical string"
    assert (
        mod.arguments_change(sent, {"command": "ls -a", "description": "list é 中"})
        == "parsed object, key order changed"
    )


def test_echo_is_read_from_the_request_of_each_api():
    body = {
        "messages": [{"role": "assistant", "content": [{"type": "text", "text": "x"}]}]
    }
    assert mod.echoed("claude", body)["text"] == "x"
    chat = {"messages": [{"role": "assistant", "content": "y", "tool_calls": []}]}
    assert mod.echoed("opencode", chat)["text"] == "y"
