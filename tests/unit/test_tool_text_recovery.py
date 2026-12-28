"""Rejected native members stay visible as text; Markdown around a call never hides it."""

import pytest
from scripts.dev.tool_parser_scaling import TOOLS

from tests.support.tool_scaling_cases import ALL_FAMILIES, scaling_format, scaling_wire
from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

# Delimiters that never close, close wrongly, or stand round the call. vLLM reads the call in all of them.
BEFORE = {
    "stray backtick": "The ` character is special.\n",
    "odd backticks": "Fix `foo in a.py.\n\nNow I run it.\n",
    "apostrophe": "it`s done.\n",
    "quotes": "``quoted'' text\n",
    "open fence": "```bash\nls\n",
    "mismatch": "`` a ` b\n",
    "tildes": "about ~~~5\n",
    "closed fence": "```bash\nls\n```\n",
}


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize("step", [1, 7, 100000])
@pytest.mark.parametrize("before", list(BEFORE))
def test_markdown_before_a_call_never_hides_it(family, step, before):
    fmt = scaling_format(family)
    if fmt.whole:
        pytest.skip("a whole-message format has no text before its call")

    def read(text):
        st = ToolCallStreamer((fmt,), tools=TOOLS, recover_text=True, incremental=True)
        out = [
            e
            for at in range(0, len(text), step)
            for e in st.process_token(text[at : at + step])
        ]
        out.extend(st.flush())
        calls = [(e.tool_call.name, e.tool_call.arguments) for e in out if e.tool_call]
        return calls, "".join(e.text for e in out)

    wire = scaling_wire(family)
    calls, text = read(wire)
    assert calls
    assert read(BEFORE[before] + wire) == (calls, BEFORE[before] + text)


def test_recovery_never_executes_invocations_quoted_in_values():
    fmt = tf.DSML
    quoted = '<｜DSML｜invoke name="weather"><｜DSML｜parameter name="days" string="false">99</｜DSML｜parameter></｜DSML｜invoke>'
    member = (
        '<｜DSML｜invoke name="weather"><｜DSML｜parameter name="city" string="true">'
        + quoted
        + "</｜DSML｜parameter></｜DSML｜invoke>"
    )
    bad = '<｜DSML｜invoke name="weather"><｜DSML｜parameter name="city" string="true">x</｜DSML｜parameter><｜DSML｜parameter name="city" string="true">y</｜DSML｜parameter></｜DSML｜invoke>'
    members = tf.recover_block_members(fmt.start + member + bad + fmt.end, fmt, TOOLS)
    calls = [c for _, calls in members for c in calls]
    import json

    assert len(calls) == 1
    assert json.loads(calls[0]["arguments"]) == {"city": quoted}
    assert bad in "".join(w for w, calls in members if not calls)


@pytest.mark.parametrize("step", [1, 7, 10000])
def test_text_example_after_a_held_call_keeps_its_order(step):
    fmt = scaling_format("qwen3_coder")
    call = scaling_wire("qwen3_coder")
    text = call + "\n```\nordinary example\n```"
    st = ToolCallStreamer((fmt,), tools=TOOLS, recover_text=True, incremental=True)
    out = [
        e
        for at in range(0, len(text), step)
        for e in st.process_token(text[at : at + step])
    ]
    out.extend(st.flush())
    complete = next(i for i, e in enumerate(out) if e.tool_call)
    assert not any(e.text.strip() for e in out[:complete])
    assert "".join(e.text for e in out[complete:]) == text[len(call) :]


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_a_call_the_model_never_finished_has_no_half_written_arguments(family):
    """The output may stop at any character. A client must never get a value cut in the middle."""
    import json

    wire = scaling_wire(family)
    for size in range(1, len(wire)):
        st = ToolCallStreamer(
            (scaling_format(family),), tools=TOOLS, recover_text=True, incremental=True
        )
        out = [e for char in wire[:size] for e in st.process_token(char)]
        out.extend(st.flush())
        for call in (e.tool_call for e in out if e.tool_call):
            for value in json.loads(call.arguments).values():
                assert value in ("SENTINEL", 1, 2, 3, 7), (size, call.arguments)
