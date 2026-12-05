"""The think-channel marker table reproduces the old static split exactly.

The frozen oracle is the pattern and the outputs of ``python/yunshu_gateway/streaming.py`` at git b279aea0c
(``_GEMMA_THINK_PATTERN``, the first step of ``extract_thinking`` without a model name); the literals below were
computed from that old pattern, not copied from the new code.
"""

from __future__ import annotations

import re

from yunshu_engine.arch import formats
from yunshu_gateway.streaming import extract_thinking

OLD_PATTERN_SOURCE = r"<start_think\s*/?\s*>(.*?)</end_think\s*/?\s*>(.*)"

# (input, old (thinking, content)) for the old pattern; None = the old pattern did not match.
ORACLE: list[tuple[str, tuple[str, str] | None]] = [
    ("<start_think/>reasoning</end_think/>answer", ("reasoning", "answer")),
    ("<start_think>a</end_think>b", ("a", "b")),
    ("<start_think />  x \n</end_think >  y\n", ("x", "y")),
    ("<start_think\n>r</end_think\n>a", ("r", "a")),
    ("<start_think/></end_think/>only", ("", "only")),
    ("<start_think/>a</end_think/>b</end_think/>c", ("a", "b</end_think/>c")),
    ("<start_think/>unclosed reasoning", None),
    ("prefix <start_think/>r</end_think/>a", None),
    ("plain answer", None),
    ("", None),
]


def test_table_is_the_old_marker_pair() -> None:
    table = formats.table("reasoning_stream")
    assert list(table.values()) == [
        (r"<start_think\s*(?:/\s*)?>", r"</end_think\s*(?:/\s*)?>")
    ]
    (open_re, close_re) = next(iter(table.values()))
    # the same language as the old source (``\s*/?\s*``), with one way to split a whitespace run (test_regex_scale)
    assert f"{open_re}(.*?){close_re}(.*)" == OLD_PATTERN_SOURCE.replace(
        r"\s*/?\s*", r"\s*(?:/\s*)?"
    )


def test_compiled_pairs_match_the_old_pattern_on_every_input() -> None:
    old = re.compile(OLD_PATTERN_SOURCE, re.DOTALL)
    for text, expected in ORACLE:
        m = old.match(text)
        got = (m.group(1).strip(), m.group(2).strip()) if m else None
        assert got == expected, text
        for open_re, close_re in formats.table("reasoning_stream").values():
            new = re.compile(rf"{open_re}(.*?){close_re}(.*)", re.DOTALL).match(text)
            assert (new is None) == (m is None), text
            if new is not None:
                assert (new.group(1).strip(), new.group(2).strip()) == expected, text


def test_extract_thinking_without_model_name_returns_the_old_values() -> None:
    for text, expected in ORACLE:
        if expected is not None:
            assert extract_thinking(text) == expected, text
    assert extract_thinking("") == ("", "")
    assert extract_thinking("plain answer") == ("", "plain answer")
    assert extract_thinking("[REASONING]r[/REASONING]a") == ("r", "a")
