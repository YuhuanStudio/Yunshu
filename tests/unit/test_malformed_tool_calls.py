"""One set of damaged calls for every format (B-276): a marker lost, doubled or cut in two never
crashes, never sends pieces that parse, and never runs arguments the model did not write."""

from __future__ import annotations

import json
import logging
import random
import re

import pytest

from yunshu_engine.tool_call_streamer import ToolCallStreamer

from . import test_cut_tool_calls as cases

PATH = "/w/a.py"


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _damaged(text, rng):
    marks = [m.span() for m in re.finditer(r"<[^<>]{1,60}>|[{}\[\]\"]", text)]
    for a, b in rng.sample(marks, min(len(marks), 12)):
        yield text[:a] + text[b:]  # lost
        yield text[:b] + text[a:b] + text[b:]  # doubled
        yield text[: (a + b) // 2] + " " + text[(a + b) // 2 :]  # split


@pytest.mark.parametrize("name", cases.ALL)
def test_a_damaged_call_is_dropped_or_read_as_written(name):
    fmt, case = cases._format(name)
    good = case.head + case.block("Read", {"path": PATH}) + case.tail
    rng = random.Random(f"{name}-276")
    for text in _damaged(good, rng):
        st = ToolCallStreamer((fmt,), tools=cases.TOOLS, incremental=True)
        outs = [
            o for i in range(0, len(text), 5) for o in st.process_token(text[i : i + 5])
        ]
        outs += st.flush()
        for o in outs:
            if o.tool_call:
                value = json.loads(o.tool_call.arguments).get("path")
                # a doubled marker may stay inside the value (it is what was written); the
                # path itself is never shortened
                assert value is None or PATH in str(value), (text, value)
