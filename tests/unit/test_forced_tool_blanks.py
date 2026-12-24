"""A forced tool call cannot be lost to blanks: between any two JSON tokens at most 32, past any indentation a model
writes. The real-model side is ``scripts/research/forced_blank_bound_check.py`` (same token ids with and without it)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from yunshu_engine import tool_call_grammar as g

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "forced_blank_bound_check",
    ROOT / "scripts" / "research" / "forced_blank_bound_check.py",
)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def test_the_check_reports_a_different_or_missing_reply():
    assert check.differing([[1], [2]], [[1], [2]]) == []
    assert check.differing([[1], [2]], [[1], [3]]) == [1]
    assert check.differing([[]], [[]]) == [0]


@pytest.mark.parametrize("forced", [True, False])
def test_only_a_forced_json_call_is_bounded(forced):
    tools = [g.ToolSpec("f", {"type": "object", "properties": {}})]
    lark = g.build_json_grammar(tools, start_id=1, end_id=2, forced=forced)
    assert ('"whitespace_pattern": "[ \\\\t\\\\n\\\\r]{0,32}"' in lark) is forced
