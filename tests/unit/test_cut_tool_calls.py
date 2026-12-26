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


# The model ends by itself inside an open call: nothing runs, and the reply must not look like a
# normal end (an agent would just stop working).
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
    _, calls, ending = await _reply(make_app, eng, name, dialect, stream)
    assert calls == [] and ending == CUT_STOP[dialect]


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


@pytest.mark.parametrize("finish", ["stop", "length"])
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
