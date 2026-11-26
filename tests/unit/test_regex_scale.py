"""Model-output regexes are linear in a whitespace run / a repeated open tag (they were cubic / quadratic).

Each scaling test times the real function on an input of size n and 4n (a loop until 20 ms have passed, so a fast
linear function is measured above the timer's noise and a slow one runs once): linear code grows ~4x, the old
patterns 16x (``<think`` + spaces, K unclosed ``<think>``) or 64x (a fence around spaces). The differential tests
compare the new code with the old patterns, copied here, on random strings built from the tag pieces."""

from __future__ import annotations

import random
import re
import time

from yunshu_engine import reasoning_parser as rp
from yunshu_engine import tool_format as tf
from yunshu_gateway import streaming

OLD_THINK_OPEN = re.compile(r"<think\s*/?\s*>", re.DOTALL)
OLD_THINK_CLOSE = re.compile(r"</think\s*/?\s*>", re.DOTALL)
OLD_THINKING = re.compile(r"<think\s*/?\s*>(.*?)</think\s*/?\s*>", re.DOTALL)
OLD_JSON_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
OLD_DS_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _per_call(fn, arg) -> float:
    calls, began = 0, time.perf_counter()
    while True:
        fn(arg)
        calls += 1
        spent = time.perf_counter() - began
        if spent >= 0.02:
            return spent / calls


def _grows_linearly(fn, make, n: int) -> None:
    small, large = _per_call(fn, make(n)), _per_call(fn, make(4 * n))
    assert large / small < 12, f"4x the input cost {large / small:.1f}x (linear ~4x)"


def test_think_tag_regex_is_linear_in_a_whitespace_run():
    _grows_linearly(rp._THINK_OPEN.search, lambda n: "answer <think" + " " * n + "more", 4000)
    _grows_linearly(rp._THINK_CLOSE.search, lambda n: "answer </think" + " " * n + "more", 4000)
    _grows_linearly(rp.GenericReasoningParser().parse, lambda n: "answer <think" + " " * n + "more", 4000)


def test_extract_thinking_is_linear_in_unclosed_open_tags():
    _grows_linearly(streaming.extract_thinking, lambda k: "<think>" * k + "xxx", 1500)


def test_json_fence_is_linear_in_the_body_whitespace():
    def body(n):
        return "```json\n" + " " * n + "x"

    _grows_linearly(lambda t: list(tf._json_candidates(t)), body, 400)


def test_deepseek_fence_is_linear_in_the_body_whitespace():
    call = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n```json\n{body}<｜tool▁call▁end｜>"

    def parse(text):
        try:
            tf._parse_deepseek(text, None)
        except ValueError:
            pass

    _grows_linearly(parse, lambda n: call.format(body="{" + " " * n + "}"), 400)


def _random_strings(pieces, count, seed):
    rng = random.Random(seed)
    for _ in range(count):
        yield "".join(rng.choice(pieces) for _ in range(rng.randint(0, 14)))


def test_think_tags_match_the_old_patterns():
    pieces = ["<think", "</think", ">", "/", " ", "\n", "x", "<", "think", "/ ", "> "]
    for text in _random_strings(pieces, 6000, 1):
        for new, old in ((rp._THINK_OPEN, OLD_THINK_OPEN), (rp._THINK_CLOSE, OLD_THINK_CLOSE)):
            assert [m.span() for m in new.finditer(text)] == [m.span() for m in old.finditer(text)], text
        block = streaming._first_think_block(text)
        m = OLD_THINKING.search(text)
        assert (block is None) == (m is None), text
        if m is not None:
            assert block == (m.start(), m.end(), m.group(1)), text


def test_json_fence_matches_the_old_pattern():
    pieces = ["```", "json", " ", "\n", "x", "{", "}", "`", "\t", "jso"]
    for raw in _random_strings(pieces, 8000, 2):
        text = raw.strip()  # the one caller strips first
        m = OLD_JSON_FENCE.match(text)
        got = tf._json_fence(text)
        assert got == (m.group(1).strip() if m else None), repr(text)


def test_deepseek_fence_matches_the_old_pattern():
    pieces = ["```", "json", " ", "\n", "x", "{", "}", "`", "\t", "jso"]
    for rest in _random_strings(pieces, 8000, 3):
        m = OLD_DS_FENCE.search(rest)
        opening = rest.find("```")
        got = None if opening < 0 else tf._fence_inner(rest, opening)
        assert got == (m.group(1).strip() if m else None), repr(rest)
