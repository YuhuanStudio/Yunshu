"""A value that quotes its format's own markers is delivered byte for byte, or the call is dropped.

The chat templates put string values in unescaped, so a file that shows the format used to be cut at
the marker and written shortened. Formats: MiniMax-M2, ATEM (Muse), LongCat, Gemma 4, FunctionGemma,
MiniCPM5, Kimi K3, DSML (DeepSeek V3.2 / V4) and GLM."""

from __future__ import annotations

import json

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

TOOLS = [
    {
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        },
    }
]


def _minimax(a):
    params = "".join(f'<parameter name="{k}">{v}</parameter>\n' for k, v in a.items())
    return f'<minimax:tool_call>\n<invoke name="Write">\n{params}</invoke>\n</minimax:tool_call>'


def _atem(a):
    params = "".join(
        f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in a.items()
    )
    return (
        f'<atem:function_calls>\n<atem:invoke name="Write">\n{params}'
        "</atem:invoke>\n</atem:function_calls>"
    )


def _longcat(a):
    pairs = "".join(
        f"<longcat_arg_key>{k}</longcat_arg_key>"
        f"<longcat_arg_value>{v}</longcat_arg_value>"
        for k, v in a.items()
    )
    return f"<longcat_tool_call>Write{pairs}</longcat_tool_call>"


def _gemma(a):
    args = ",".join(f'{k}:<|"|>{v}<|"|>' for k, v in a.items())
    return f"<|tool_call>call:Write{{{args}}}<tool_call|>"


def _function_gemma(a):
    args = ",".join(f"{k}:<escape>{v}<escape>" for k, v in a.items())
    return f"<start_function_call>call:Write{{{args}}}<end_function_call>"


def _minicpm(a):
    params = "".join(f'<param name="{k}">{v}</param>' for k, v in a.items())
    return f'<function name="Write">{params}</function>'


def _kimi_k3(a):
    params = "".join(
        f'<|open|>argument key="{k}" type="string"<|sep|>{v}<|close|>argument<|sep|>\n'
        for k, v in a.items()
    )
    return (
        f'<|open|>tools<|sep|>\n<|open|>call tool="Write" index="1"<|sep|>\n{params}'
        "<|close|>call<|sep|>\n<|close|>tools<|sep|>"
    )


def _dsml(block):
    def render(a):
        params = "".join(
            f'<｜DSML｜parameter name="{k}" string="true">{v}</｜DSML｜parameter>\n'
            for k, v in a.items()
        )
        return (
            f'<｜DSML｜{block}>\n<｜DSML｜invoke name="Write">\n{params}'
            f"</｜DSML｜invoke>\n</｜DSML｜{block}>"
        )

    return render


def _glm(a):
    pairs = "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in a.items()
    )
    return f"<tool_call>Write{pairs}</tool_call>"


# format -> (writer, the markers a value may quote)
FORMATS = {
    "minimax_m2": (_minimax, ["</parameter>", "</invoke>", "</minimax:tool_call>"]),
    "atem": (_atem, ["</atem:parameter>", "</atem:invoke>", "</atem:function_calls>"]),
    "muse_spark": (_atem, ["</atem:parameter>", "</atem:function_calls>"]),
    "longcat": (_longcat, ["</longcat_arg_value>", "</longcat_tool_call>"]),
    "gemma4": (_gemma, ['<|"|>', "<tool_call|>"]),
    "function_gemma": (_function_gemma, ["<escape>", "<end_function_call>"]),
    "minicpm5": (_minicpm, ["</param>", "</function>"]),
    "kimi_k3": (_kimi_k3, ["<|close|>argument<|sep|>", "<|close|>tools<|sep|>"]),
    "deepseek_v32": (
        _dsml("function_calls"),
        ["</｜DSML｜parameter>", "</｜DSML｜invoke>", "</｜DSML｜function_calls>"],
    ),
    "deepseek_v4": (
        _dsml("tool_calls"),
        ["</｜DSML｜parameter>", "</｜DSML｜invoke>", "</｜DSML｜tool_calls>"],
    ),
    "glm47": (_glm, ["</arg_value>", "</tool_call>"]),
}

_OWN = {"deepseek_v32": tf.DSML, "deepseek_v4": tf.DSML_V4, "glm47": tf.GLM}


def _format(name):
    fmt = _OWN.get(name) or tf._upstream(name)
    if fmt is None:
        pytest.skip(f"{name} parser is not installed")
    return fmt


def _values(markers):
    return [
        *[f"echo '{m}' > a; rm b" for m in markers],
        f"markers: {' x '.join(markers)} end",
        "# Format\n\n" + "".join(f"close with {m}; then go on.\n" for m in markers),
        f"{markers[0]}\nthe second half of the file",
    ]


def _cases():
    for name, (_, markers) in FORMATS.items():
        for i, value in enumerate(_values(markers)):
            yield pytest.param(name, value, id=f"{name}-{i}")


def _stream(fmt, chunks, *, cut=False):
    st = ToolCallStreamer((fmt,), tools=TOOLS)
    outs = []
    for chunk in chunks:
        outs += st.process_token(chunk)
    outs += st.flush(cut=cut)
    calls = [json.loads(o.tool_call.arguments) for o in outs if o.tool_call]
    return calls, "".join(o.text for o in outs)


def _parsed(fmt, text, **kw):
    calls, _ = tf.parse_tool_output(text, (fmt,), TOOLS, **kw)
    return [json.loads(c["arguments"]) for c in calls]


@pytest.mark.parametrize(("name", "content"), list(_cases()))
def test_a_value_with_the_formats_markers_arrives_whole(name, content):
    fmt = _format(name)
    args = {"path": "/w/a", "content": content}
    text = FORMATS[name][0](args)
    if fmt.span.raw_parameter and _parsed(fmt, text) != [args]:
        # DSML and GLM keep their older block-end rule: a closer and then the block's end
        # quoted in a value drops the call, it is never delivered shortened
        assert _parsed(fmt, text) == [] and _stream(fmt, list(text))[0] == []
        return
    assert _parsed(fmt, text) == [args]
    # every place the stream can be split in two, then a token at a time
    for i in range(1, len(text)):
        assert _stream(fmt, [text[:i], text[i:]]) == ([args], ""), i
    assert _stream(fmt, list(text)) == ([args], "")


@pytest.mark.parametrize(("name", "content"), list(_cases()))
def test_no_truncation_point_delivers_a_shortened_value(name, content):
    fmt = _format(name)
    args = {"path": "/w/a", "content": content}
    text = FORMATS[name][0](args)
    for end in range(1, len(text)):
        for cut in (True, False):
            for got in _parsed(fmt, text[:end], cut=cut):
                # a call that stopped between two arguments has fewer, never a shorter one
                assert all(got[k] == args[k] for k in got), (end, cut, got)


@pytest.mark.parametrize("name", list(FORMATS))
def test_the_whole_closing_sequence_in_a_value_never_shortens_it(name):
    """Ambiguous by construction: the call is delivered whole or not at all."""
    fmt = _format(name)
    render = FORMATS[name][0]
    example = render({"path": "/x", "content": "example"})
    inner = render({"path": "/w/a", "content": "@@"})
    tail = inner[inner.index("@@") + 2 :]
    for content in (f"see:\n{example}\nthat was it", f"a{tail} b", f"a{tail}"):
        args = {"path": "/w/a", "content": content}
        text = render(args)
        for got in (_parsed(fmt, text), _stream(fmt, list(text))[0]):
            assert all(g == args for g in got), (content, got)


@pytest.mark.parametrize("name", list(FORMATS))
def test_two_plain_calls_stay_two(name):
    fmt = _format(name)
    render = FORMATS[name][0]
    calls = [{"path": "/a", "content": "one"}, {"path": "/b", "content": "two"}]
    text = "\n".join(render(a) for a in calls)
    assert _parsed(fmt, text) == calls
    assert _stream(fmt, list(text))[0] == calls
