"""A tool call the output was cut inside of is never delivered (finding A1).

Every tool format x the three dialects x stream / non-stream x cut inside the second call's name, a
parameter name, a string value, and between the two calls. The only call a client may get is one that
was complete, with exactly the arguments the model wrote; the stop reason says the output was cut.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import (
    FakeEngine,
    Script,
    asgi_call,
    parse_sse,
    request_for,
    running_app,
)

FIRST = ("Read", {"path": "/w/a.py"})
SECOND = ("Bash", {"command": "rm -rf /w/build/output"})
TOOLS = [
    {
        "name": "Read",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
    {
        "name": "Bash",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
    },
]


@dataclass(frozen=True)
class Case:
    """How one format writes ``calls``: ``head`` + the calls joined by ``sep`` + ``tail``."""

    block: object  # (name, args) -> str
    head: str = ""
    sep: str = ""
    tail: str = ""


def _xml(n, a):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in a.items())
    return f"<function={n}>\n{params}</function>\n"


def _json(n, a, key="arguments", name="name"):
    return json.dumps({name: n, key: a})


def _own(block, start, end, sep=""):
    return Case(lambda n, a: f"{start}{block(n, a)}{end}", sep=sep)


def _glm(n, a):
    return n + "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in a.items()
    )


def _deepseek(n, a):
    return (
        f"<｜tool▁call▁begin｜>function<｜tool▁sep｜>{n}\n```json\n{json.dumps(a)}\n```"
        "<｜tool▁call▁end｜>"
    )


def _dsml(tag):
    def block(n, a):
        params = "".join(
            f'<｜DSML｜parameter name="{k}" string="true">{v}</｜DSML｜parameter>\n'
            for k, v in a.items()
        )
        return f'<｜DSML｜invoke name="{n}">\n{params}</｜DSML｜invoke>\n'

    return Case(block, head=f"<｜DSML｜{tag}>\n", tail=f"</｜DSML｜{tag}>")


def _pythonic(n, a):
    return f"{n}({', '.join(f'{k}={json.dumps(v)}' for k, v in a.items())})"


_W = "<tool_call>", "</tool_call>"
OWN = {
    "hermes": (tf.HERMES, _own(_json, *_W)),
    "yunshu_json": (tf.INJECTED_JSON, _own(_json, *_W)),
    "glm47": (tf.GLM, _own(_glm, *_W)),
    "deepseek": (
        tf.DEEPSEEK,
        Case(
            _deepseek,
            head="<｜tool▁calls▁begin｜>",
            tail="<｜tool▁calls▁end｜>",
        ),
    ),
    "deepseek_v32": (tf.DSML, _dsml("function_calls")),
    "deepseek_v4": (tf.DSML_V4, _dsml("tool_calls")),
    "kimi_k2": (
        tf.KIMI,
        Case(
            lambda n, a: (
                f"<|tool_call_begin|>functions.{n}:0<|tool_call_argument_begin|>"
                f"{json.dumps(a)}<|tool_call_end|>"
            ),
            head="<|tool_calls_section_begin|>",
            tail="<|tool_calls_section_end|>",
        ),
    ),
    "harmony": (
        tf.HARMONY,
        Case(
            lambda n, a: (
                f"<|start|>assistant<|channel|>commentary to=functions.{n}"
                f"<|message|>{json.dumps(a)}<|call|>"
            )
        ),
    ),
    "mistral": (
        tf.MISTRAL,
        Case(lambda n, a: _json(n, a), head="[TOOL_CALLS][", sep=", ", tail="]"),
    ),
    "mistral_args": (
        tf.MISTRAL,
        Case(lambda n, a: f"[TOOL_CALLS]{n}[ARGS]{json.dumps(a)}"),
    ),
    "phi4_mini": (
        tf.PHI,
        Case(_json, head="<|tool_call|>[", sep=", ", tail="]<|/tool_call|>"),
    ),
    "llama3_json": (tf.LLAMA_JSON, Case(_json, sep="; ")),
    "json_message": (tf.JSON_MESSAGE, Case(_json, sep="\n")),
    "llama3_pythonic": (tf.PYTHONIC, Case(_pythonic, head="[", sep=", ", tail="]")),
    "pythonic": (
        tf.PYTHONIC_TAGGED,
        Case(
            _pythonic,
            head="<|tool_call_start|>[",
            sep=", ",
            tail="]<|tool_call_end|>",
        ),
    ),
}

# upstream parser modules (mlx-vlm / mlx-lm): their own wire syntax
UPSTREAM = {
    "qwen3_coder": _own(_xml, *_W),
    "json_tools": _own(_json, *_W),
    "minimax_m2": Case(
        lambda n, a: (
            f'<invoke name="{n}">\n'
            + "".join(f'<parameter name="{k}">{v}</parameter>\n' for k, v in a.items())
            + "</invoke>\n"
        ),
        head="<minimax:tool_call>\n",
        tail="</minimax:tool_call>",
    ),
    "atem": Case(
        lambda n, a: (
            f'<atem:invoke name="{n}">\n'
            + "".join(
                f'<atem:parameter name="{k}">{v}</atem:parameter>\n'
                for k, v in a.items()
            )
            + "</atem:invoke>\n"
        ),
        head="<atem:function_calls>\n",
        tail="</atem:function_calls>",
    ),
    "cohere2_moe": Case(
        lambda n, a: _json(n, a, key="parameters", name="tool_name"),
        head="<|START_ACTION|>[",
        sep=", ",
        tail="]<|END_ACTION|>",
    ),
    "gemma4": _own(
        lambda n, a: (
            f"call:{n}{{" + ",".join(f'{k}:<|"|>{v}<|"|>' for k, v in a.items()) + "}"
        ),
        "<|tool_call>",
        "<tool_call|>",
    ),
    "function_gemma": _own(
        lambda n, a: (
            f"call:{n}{{"
            + ",".join(f"{k}:<escape>{v}<escape>" for k, v in a.items())
            + "}"
        ),
        "<start_function_call>",
        "<end_function_call>",
    ),
    "glm47": _own(_glm, *_W),
    "longcat": _own(
        lambda n, a: (
            n
            + "".join(
                f"<longcat_arg_key>{k}</longcat_arg_key>"
                f"<longcat_arg_value>{v}</longcat_arg_value>"
                for k, v in a.items()
            )
        ),
        "<longcat_tool_call>",
        "</longcat_tool_call>",
    ),
    "minicpm5": Case(
        lambda n, a: (
            f'<function name="{n}">'
            + "".join(f'<param name="{k}">{v}</param>' for k, v in a.items())
            + "</function>"
        )
    ),
    "kimi_k3": Case(
        lambda n, a: (
            f'<|open|>call tool="{n}" index="1"<|sep|>'
            + "".join(
                f'<|open|>argument key="{k}" type="string"<|sep|>{v}'
                "<|close|>argument<|sep|>"
                for k, v in a.items()
            )
            + "<|close|>call<|sep|>"
        ),
        head="<|open|>tools<|sep|>",
        tail="<|close|>tools<|sep|>",
    ),
}


def _cuts(case: Case) -> dict[str, str]:
    first, second = case.block(*FIRST), case.block(*SECOND)
    done = case.head + first + case.sep
    name_at = second.index(SECOND[0]) + 2
    value_at = second.index("/w/build") + 4
    key_at = second.index("command") + 3
    return {
        "name": done + second[:name_at],
        "parameter": done + second[:key_at],
        "string": done + second[:value_at],
        "between": done,
    }


def _format(name: str) -> tuple:
    if name in OWN:
        return OWN[name]
    fmt = tf._upstream(name.removeprefix("upstream:"))
    if fmt is None:
        pytest.skip(f"{name} is not installed")
    return fmt, UPSTREAM[name.removeprefix("upstream:")]


ALL = [*OWN, *(f"upstream:{n}" for n in UPSTREAM)]


def _calls(outs):
    return [
        (o.tool_call.name, json.loads(o.tool_call.arguments))
        for o in outs
        if o.tool_call
    ]


@pytest.mark.parametrize("where", ["name", "parameter", "string", "between"])
@pytest.mark.parametrize("name", ALL)
def test_only_complete_calls_leave_a_cut_output(name, where):
    fmt, case = _format(name)
    formats = (fmt, *tf.fallback_formats())
    text = _cuts(case)[where]
    for step in (3, len(text)):
        st = ToolCallStreamer(formats, tools=TOOLS)
        outs = []
        for i in range(0, len(text), step):
            outs += st.process_token(text[i : i + step])
        outs += st.flush(cut=True)
        got = _calls(outs)
        assert got == [FIRST], (step, got)
    calls, _ = tf.parse_tool_output(text, formats, TOOLS, cut=True)
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [FIRST]
    # a whole, closed call before the cut is still delivered
    whole = case.head + case.block(*FIRST) + case.tail
    calls, _ = tf.parse_tool_output(whole, formats, TOOLS, cut=True)
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [FIRST], whole


@pytest.mark.parametrize(
    "body",
    [
        "<tool_call>\n<function=Bash>\n<parameter=command>\nrm -rf /w/build",
        "<tool_call>\n<function=Read>\n<parameter=path>\n/a\n</parameter>\n"
        "<parameter=path>\n/b",
    ],
)
def test_a_natural_stop_inside_a_parameter_value_is_not_repaired(body):
    fmt, _ = _format("upstream:qwen3_coder")
    calls, _ = tf.parse_tool_output(body, (fmt,), TOOLS)
    assert calls == []


def test_a_cut_after_prose_mentioning_the_marker_keeps_the_text():
    text = "Wrap calls in the `<tool_call>` tag, then"
    calls, rest = tf.parse_tool_output(text, tf.fallback_formats(), TOOLS, cut=True)
    assert calls == [] and rest == text


# ── the three dialects, over HTTP ───────────────────────────────────────────

CUT_STOP = {"openai": "length", "anthropic": "max_tokens", "responses": "incomplete"}


def _delivered(dialect: str, stream: bool, response) -> tuple[list, str | None]:
    """(complete calls a client assembles, the reported ending)."""
    calls: list = []
    ending = None
    if not stream:
        body = response.json()
        if dialect == "openai":
            choice = body["choices"][0]
            for c in choice["message"].get("tool_calls") or []:
                calls.append((c["function"]["name"], c["function"]["arguments"]))
            ending = choice["finish_reason"]
        elif dialect == "anthropic":
            calls = [
                (b["name"], json.dumps(b["input"]))
                for b in body["content"]
                if b["type"] == "tool_use"
            ]
            ending = body["stop_reason"]
        else:
            calls = [
                (i["name"], i["arguments"])
                for i in body["output"]
                if i["type"] == "function_call"
            ]
            ending = body["status"]
    else:
        opened: dict = {}
        for _, data in parse_sse(response.text):
            if data == "[DONE]":
                continue
            ev = json.loads(data) if isinstance(data, str) else data
            if dialect == "openai":
                for ch in ev.get("choices") or []:
                    for c in ch["delta"].get("tool_calls") or []:
                        slot = opened.setdefault(c["index"], ["", ""])
                        slot[0] += c["function"].get("name") or ""
                        slot[1] += c["function"].get("arguments") or ""
                    ending = ch.get("finish_reason") or ending
            elif dialect == "anthropic":
                if ev["type"] == "content_block_start":
                    if ev["content_block"]["type"] == "tool_use":
                        opened[ev["index"]] = [ev["content_block"]["name"], ""]
                elif ev["type"] == "content_block_delta" and ev["index"] in opened:
                    opened[ev["index"]][1] += ev["delta"].get("partial_json", "")
                elif ev["type"] == "message_delta":
                    ending = ev["delta"]["stop_reason"]
            else:
                item = ev.get("item") or {}
                if (
                    ev["type"] == "response.output_item.done"
                    and item.get("type") == "function_call"
                ):
                    opened[ev["output_index"]] = [item["name"], item["arguments"]]
                if ev["type"] in ("response.completed", "response.incomplete"):
                    ending = ev["response"]["status"]
        # arguments are sent while they are written: what does not parse is a call
        # that was never completed, and a client that reads it fails instead of running it
        calls = [tuple(v) for _, v in sorted(opened.items()) if _parses(v[1])]
    return [(n, json.loads(a)) for n, a in calls], ending


def _parses(text):
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _script(text, finish):
    return Script(
        *[("text", text[i : i + 7]) for i in range(0, len(text), 7)],
        ("finish", finish),
    )


async def _reply(make_app, eng, name, dialect, stream, **extra):
    eng._yunshu_tool_formats = (_format(name)[0], *tf.fallback_formats())
    path, body = request_for(dialect, stream)
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    body.update(extra)
    app = make_app(eng)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
        assert r.status == 200, r.text
    return r, *_delivered(dialect, stream, r)


async def _over_http(make_app, name, dialect, stream, where, finish):
    eng = FakeEngine(_script(_cuts(_format(name)[1])[where], finish))
    r, calls, ending = await _reply(make_app, eng, name, dialect, stream)
    assert calls == [FIRST]
    assert ending == CUT_STOP[dialect]
    if not stream:  # a stream has sent the start of the dropped call, never its end
        assert "/w/b" not in r.text


async def test_resumption_keeps_complete_call_and_drops_cut_json(make_app):
    eng = FakeEngine(_script(_cuts(_format("hermes")[1])["string"], "length"))
    r, calls, ending = await _reply(
        make_app, eng, "hermes", "anthropic", False, resumption={"type": "enabled"}
    )
    assert calls == [FIRST]
    assert ending == "max_tokens"
    assert r.json()["stop_details"]["resumption"] == {"type": "unavailable"}


@pytest.mark.parametrize("where", ["name", "parameter", "string", "between"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("name", ALL)
async def test_a_cut_reply_over_http(make_app, name, dialect, stream, where):  # noqa: F811
    await _over_http(make_app, name, dialect, stream, where, "length")


@pytest.mark.parametrize("finish", ["timeout", "memory_limit"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_every_engine_cut_is_reported(make_app, dialect, stream, finish):  # noqa: F811
    await _over_http(make_app, "hermes", dialect, stream, "string", finish)


# The model ends by itself inside an open call: report a protocol error, with its wire text.
LOST = {
    "upstream:qwen3_coder": "<tool_call>\n<function=Bash>\n<parameter=command>\nls -la",
    "hermes": '<tool_call>{"name": "Bash", "arguments": {"command": "ls -',
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("name", list(LOST))
async def test_a_call_lost_at_a_natural_stop_is_reported(
    make_app, name, dialect, stream
):  # noqa: F811
    eng = FakeEngine(_script(LOST[name], "stop"))
    eng._yunshu_tool_formats = (_format(name)[0], *tf.fallback_formats())
    path, body = request_for(dialect, stream)
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    app = make_app(eng)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    assert r.status == 200, r.text
    calls, ending = _delivered(dialect, stream, r)
    assert calls == []
    assert (
        ending
        == {"openai": "stop", "anthropic": "end_turn", "responses": "completed"}[
            dialect
        ]
    )
    assert LOST[name] in _content(dialect, stream, r)
    _closed_blocks(dialect, stream, r)


class _StopStringEngine(FakeEngine):
    """The final output says a client stop string ended it."""

    async def _run_inner(self, kwargs):
        async for out in super()._run_inner(kwargs):
            if out.finished:
                out.matched_stop = "<parameter=content>"
                out.stopped_by_stop_sequence = True
            yield out


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_a_stop_string_between_parameters_sends_no_half_call(
    make_app,
    dialect,
    stream,  # noqa: F811
):
    text = "<tool_call>\n<function=Read>\n<parameter=path>\n/w/a.py\n</parameter>\n"
    eng = _StopStringEngine(_script(text, "stop"))
    _, calls, _ = await _reply(make_app, eng, "upstream:qwen3_coder", dialect, stream)
    assert calls == []


# A broken block beside a good call, at the model's own stop: the good call must still be run.
BROKEN = '<tool_call>\n{"oops": [1, 2\n</tool_call>\n'
GOOD = '<tool_call>{"name": "Read", "arguments": {"path": "/w/a.py"}}</tool_call>'
TOOL_END = {"openai": "tool_calls", "anthropic": "tool_use", "responses": "completed"}


@pytest.mark.parametrize("finish", ["length"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_a_delivered_call_keeps_the_tool_ending(
    make_app,
    dialect,
    stream,
    finish,  # noqa: F811
):
    eng = FakeEngine(_script(BROKEN + GOOD, finish))
    _, calls, ending = await _reply(make_app, eng, "hermes", dialect, stream)
    assert calls == [FIRST]
    assert ending == (TOOL_END if finish == "stop" else CUT_STOP)[dialect]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("name", ["upstream:qwen3_coder", "glm47", "deepseek_v32"])
async def test_repeated_parameter_is_text_unless_already_opened(
    make_app, name, dialect, stream
):  # noqa: F811
    fmt, case = _format(name)
    text = case.head + case.block(*FIRST) + case.tail
    if name == "upstream:qwen3_coder":
        text = text.replace(
            "</function>", "<parameter=path>\n/b\n</parameter>\n</function>"
        )
    elif name == "glm47":
        text = text.replace(
            "</tool_call>",
            "<arg_key>path</arg_key><arg_value>/b</arg_value></tool_call>",
        )
    else:
        text = text.replace(
            "</｜DSML｜invoke>",
            '<｜DSML｜parameter name="path" string="true">/b</｜DSML｜parameter></｜DSML｜invoke>',
        )
    eng = FakeEngine(_script(text, "stop"))
    eng._yunshu_tool_formats = (fmt, *tf.fallback_formats())
    path, body = request_for(dialect, stream)
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    app = make_app(eng)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    assert r.status == 200, r.text
    calls, ending = _delivered(dialect, stream, r)
    assert calls == ([("Read", {"path": "/b"})] if stream else [])
    normal = {"openai": "stop", "anthropic": "end_turn", "responses": "completed"}
    assert ending == (TOOL_END[dialect] if stream else normal[dialect])
    assert (text in _content(dialect, stream, r)) is not stream
    _closed_blocks(dialect, stream, r)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_unreadable_call_beside_a_good_call_is_not_silent(
    make_app, dialect, stream
):  # noqa: F811
    text = BROKEN + GOOD
    eng = FakeEngine(_script(text, "stop"))
    eng._yunshu_tool_formats = (tf.HERMES, *tf.fallback_formats())
    path, body = request_for(dialect, stream)
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    app = make_app(eng)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    assert r.status == 200, r.text
    calls, ending = _delivered(dialect, stream, r)
    assert calls == [FIRST]
    assert ending == TOOL_END[dialect]
    assert BROKEN.rstrip() in _content(dialect, stream, r)
    _closed_blocks(dialect, stream, r)


def _events(response):
    return [
        json.loads(data) if isinstance(data, str) else data
        for _, data in parse_sse(response.text)
        if data != "[DONE]"
    ]


def _content(dialect, stream, response):
    if not stream:
        body = response.json()
        if dialect == "openai":
            return body["choices"][0]["message"].get("content") or ""
        if dialect == "anthropic":
            return "".join(b["text"] for b in body["content"] if b["type"] == "text")
        return "".join(
            c["text"]
            for b in body["output"]
            if b["type"] == "message"
            for c in b["content"]
        )
    events = _events(response)
    if dialect == "openai":
        return "".join(
            c["delta"].get("content") or ""
            for e in events
            for c in e.get("choices", [])
        )
    if dialect == "anthropic":
        return "".join(e.get("delta", {}).get("text", "") for e in events)
    return "".join(
        e.get("delta", "") for e in events if e["type"] == "response.output_text.delta"
    )


def _closed_blocks(dialect, stream, response):
    if not stream:
        return
    events = _events(response)
    assert not any(e.get("error") or e.get("type") == "response.failed" for e in events)
    if dialect == "anthropic":
        assert [e["index"] for e in events if e["type"] == "content_block_start"] == [
            e["index"] for e in events if e["type"] == "content_block_stop"
        ]
    elif dialect == "responses":
        assert [
            e["output_index"]
            for e in events
            if e["type"] == "response.output_item.added"
        ] == [
            e["output_index"]
            for e in events
            if e["type"] == "response.output_item.done"
        ]


@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("text", [GOOD + BROKEN, BROKEN + GOOD, GOOD + BROKEN + GOOD])
async def test_valid_calls_survive_bad_neighbors(make_app, dialect, stream, text):
    eng = FakeEngine(_script(text, "stop"))
    r, calls, ending = await _reply(make_app, eng, "hermes", dialect, stream)
    assert calls == [FIRST] * text.count(GOOD)
    assert ending == TOOL_END[dialect]
    assert BROKEN.rstrip() in _content(dialect, stream, r)
    _closed_blocks(dialect, stream, r)


@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("before", ["The ` character.\n", "```bash\nls\n", "~~~\n"])
async def test_an_open_markdown_delimiter_does_not_hide_a_call(
    make_app, dialect, stream, before
):
    eng = FakeEngine(_script(before + GOOD, "stop"))
    r, calls, ending = await _reply(make_app, eng, "hermes", dialect, stream)
    assert calls == [FIRST]
    assert ending == TOOL_END[dialect]
    assert before.strip() in _content(dialect, stream, r)
    _closed_blocks(dialect, stream, r)


@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_malformed_call_logs_never_hold_model_text(
    make_app, dialect, stream, caplog
):
    secret = "private-file-DO-NOT-LOG-128"
    text = '<tool_call>{"name":"Read","arguments":' + secret + "</tool_call>"
    eng = FakeEngine(_script(text, "stop"))
    r, _, _ = await _reply(make_app, eng, "hermes", dialect, stream)
    assert secret in _content(dialect, stream, r)
    assert secret not in caplog.text


@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("family", ["hermes", "llama3_json", "llama3_pythonic"])
async def test_forced_bad_call_keeps_structured_error_without_reply_text(
    make_app, dialect, stream, caplog, family
):
    secret = "private-file-DO-NOT-LOG-128"
    text = BROKEN.replace('"oops"', '"' + secret + '"')
    if family == "llama3_json":
        text = '{"name":"Read","arguments":{"' + secret + '":}}'
    elif family == "llama3_pythonic":
        text = f"[Read(path={secret!r}, oops=)]"
    eng = FakeEngine(_script(text, "stop"))
    fmt, _ = _format(family)
    eng._yunshu_tool_formats = (fmt,)
    # Admission grammar validation is covered separately. Inject a malformed engine
    # result after admission to exercise the output contract.
    eng.validate_forced_tools = lambda *_: None
    path, body = request_for(dialect, stream)
    body["tools"] = [
        {"type": "function", "function": t}
        if dialect == "openai"
        else {"name": t["name"], "input_schema": t["parameters"]}
        if dialect == "anthropic"
        else {"type": "function", **t}
        for t in TOOLS
    ]
    body["tool_choice"] = {"type": "any"} if dialect == "anthropic" else "required"
    app = make_app(eng)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    assert r.status == (200 if stream else 500), r.text
    errors = (
        [e.get("error") or e.get("response", {}).get("error") for e in _events(r)]
        if stream
        else [r.json()["error"]]
    )
    assert any(e and "could not be read" in e["message"] for e in errors), r.text
    assert secret not in json.dumps(errors)
    assert secret not in caplog.text


def _bad_parameter(name, case):
    good = case.block(*FIRST)
    if name == "upstream:qwen3_coder":
        bad = good.replace(
            "</function>", "<parameter=path>other</parameter></function>"
        )
    elif name == "glm47":
        bad = good.replace(
            "</tool_call>",
            "<arg_key>path</arg_key><arg_value>other</arg_value></tool_call>",
        )
    else:
        bad = good.replace(
            "</｜DSML｜invoke>",
            '<｜DSML｜parameter name="path" string="true">other</｜DSML｜parameter></｜DSML｜invoke>',
        )
    return bad


@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", ["upstream:qwen3_coder", "glm47", "deepseek_v32"])
async def test_repeated_native_parameter_between_good_calls(
    make_app, dialect, stream, name
):
    _, case = _format(name)
    first = case.block(*FIRST)
    last = case.block(*SECOND)
    bad = _bad_parameter(name, case)
    text = case.head + first + bad + last + case.tail
    eng = FakeEngine(_script(text, "stop"))
    r, calls, ending = await _reply(make_app, eng, name, dialect, stream)
    opened = stream and name != "deepseek_v32"
    assert calls == [FIRST] + ([("Read", {"path": "other"})] if opened else []) + [
        SECOND
    ]
    assert ending == TOOL_END[dialect]
    assert (bad.rstrip() in _content(dialect, stream, r)) is not opened
    _closed_blocks(dialect, stream, r)
    if dialect != "openai" and not opened:
        if stream:
            blocks = [
                e.get("content_block") or e.get("item")
                for e in _events(r)
                if e.get("type")
                in ("content_block_start", "response.output_item.added")
            ]
        else:
            body = r.json()
            blocks = body["content"] if dialect == "anthropic" else body["output"]
        kinds = [b["type"] for b in blocks]
        call_kind = "tool_use" if dialect == "anthropic" else "function_call"
        text_kind = "text" if dialect == "anthropic" else "message"
        # A streamed rejected call may already have opened its own block.
        positions = [i for i, kind in enumerate(kinds) if kind == call_kind]
        assert text_kind in kinds[positions[0] + 1 : positions[-1]]


@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_opened_repeated_parameter_stays_one_call_then_next_survives(
    make_app, dialect
):
    _, case = _format("upstream:qwen3_coder")
    bad = _bad_parameter("upstream:qwen3_coder", case).replace(
        "/w/a.py", "private-content-" * 100
    )
    text = bad + case.block(*SECOND)
    eng = FakeEngine(_script(text, "stop"))
    r, calls, ending = await _reply(
        make_app, eng, "upstream:qwen3_coder", dialect, True
    )
    assert calls == [("Read", {"path": "other"}), SECOND]
    assert ending == TOOL_END[dialect]
    assert bad.rstrip() not in _content(dialect, True, r)
    _closed_blocks(dialect, True, r)
    if dialect == "responses":
        events = _events(r)
        incomplete = [
            e["item"]
            for e in events
            if e["type"] == "response.output_item.done"
            and e["item"].get("status") == "incomplete"
        ]
        assert incomplete == []
        complete = [
            e["item"]
            for e in events
            if e["type"] == "response.output_item.done"
            and e["item"].get("type") == "function_call"
        ]
        assert len(complete) == 2
        sent = "".join(
            e["delta"]
            for e in events
            if e["type"] == "response.function_call_arguments.delta"
            and e["item_id"] == complete[0]["id"]
        )
        assert complete[0]["arguments"] == sent
        assert json.loads(sent) == {"path": "other"}


@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_long_arguments_keep_flowing_through_every_api(
    make_app, dialect, monkeypatch
):
    fmt, case = _format("upstream:qwen3_coder")
    args = {"path": "some ordinary file contents " * 800}
    text = case.head + case.block("Read", args) + case.tail
    original = ToolCallStreamer.process_token
    updates, seen = [], 0

    def observed(self, token):
        nonlocal seen
        seen += 1
        events = original(self, token)
        if any(e.tool_call_args_delta for e in events):
            updates.append(seen)
        return events

    monkeypatch.setattr(ToolCallStreamer, "process_token", observed)
    r, calls, ending = await _reply(
        make_app,
        FakeEngine(_script(text, "stop")),
        "upstream:qwen3_coder",
        dialect,
        True,
    )
    assert calls == [("Read", args)]
    assert ending == TOOL_END[dialect]
    assert len(updates) > 100
    assert max(b - a for a, b in zip(updates, updates[1:], strict=False)) <= 9
    events = _events(r)
    if dialect == "openai":
        pieces = [
            c
            for e in events
            for ch in e.get("choices", [])
            for c in ch["delta"].get("tool_calls", [])
            if c["function"].get("arguments")
        ]
    elif dialect == "anthropic":
        pieces = [
            e for e in events if e.get("delta", {}).get("type") == "input_json_delta"
        ]
    else:
        pieces = [
            e for e in events if e["type"] == "response.function_call_arguments.delta"
        ]
    assert len(pieces) >= len(updates)


# The model ends its turn by itself inside a call (natural stop, no limit): a call is sent with what was
# written out or not at all, never with a number cut short or with arguments made up.
_STOP_TOOLS = [
    TOOLS[0],
    {
        "name": "Bash",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
            },
        },
    },
]
_STOP_ARGS = {"command": "rm -rf /w/build/output", "timeout": 600}


@pytest.mark.parametrize("limit", [False, True], ids=["own_stop", "cut"])
@pytest.mark.parametrize("name", ALL)
def test_a_call_the_model_stopped_writing_is_never_sent_with_other_arguments(
    name, limit
):
    fmt, case = _format(name)
    formats = (fmt, *tf.fallback_formats())
    done = case.head + case.block(*FIRST) + case.sep
    second = case.block("Bash", _STOP_ARGS)
    allowed = [_STOP_ARGS]
    if name == "upstream:qwen3_coder":
        # a closed parameter with nothing open behind it is a finished call without its closer
        allowed.append({"command": _STOP_ARGS["command"]})
    for cut in range(1, len(second) + 1):
        text = done + second[:cut]
        st = ToolCallStreamer(formats, tools=_STOP_TOOLS)
        outs = []
        for i in range(0, len(text), 3):
            outs += st.process_token(text[i : i + 3])
        outs += st.flush(cut=limit)
        lost: list = []
        whole, rest = tf.parse_tool_output(
            text, formats, _STOP_TOOLS, cut=limit, lost=lost
        )
        # what was left out is said: as text, or as the note that a call did not arrive
        if len(_calls(outs)) == 1 and "rm -rf" in second[:cut]:
            assert st.not_delivered or any(o.text for o in outs), second[:cut]
        for got in (
            _calls(outs),
            [(c["name"], json.loads(c["arguments"])) for c in whole],
        ):
            assert all(a in allowed for n, a in got if n == "Bash"), (second[:cut], got)
            assert got[:1] == [FIRST], (second[:cut], got)


@pytest.mark.parametrize(
    "answer",
    [
        '{"city": "Taipei", "degrees": 20}',
        '{"name": "Ada", "role": "admin"}',
        "[1, 2, 3]",
        '[{"command": "ls"}]',
        '```python\nrows = [run(x) for x in {"a": 1}]\n```',
        '{"city": "Taipei"}\n{"city": ',
        '{"name": "Bash", "parameters": {"command": "ls"}}\nThat call lists the folder.',
    ],
)
@pytest.mark.parametrize("name", ["llama3_json", "json_message", "llama3_pythonic"])
def test_an_answer_that_is_no_call_stays_an_answer(name, answer):
    fmt, _ = _format(name)
    formats = (fmt, *tf.fallback_formats())
    st = ToolCallStreamer(formats, tools=_STOP_TOOLS)
    outs = []
    for i in range(0, len(answer), 3):
        outs += st.process_token(answer[i : i + 3])
    outs += st.flush(cut=False)
    calls, rest = tf.parse_tool_output(answer, formats, _STOP_TOOLS)
    assert not _calls(outs) and not calls, (calls, _calls(outs))
    assert "".join(o.text or "" for o in outs).strip() == answer.strip()
    assert rest.strip() == answer.strip()
