# Upstream (inspired): Blaizzy/mlx-vlm (MIT) mlx_vlm/tools/registry.py @ v0.7.3
# Upstream (inspired): vllm-project/vllm (Apache-2.0) tests/tool_parsers/test_qwen3coder_tool_parser.py, test_gemma4_tool_parser.py @ 68088ed
# Upstream (inspired): ml-explore/mlx-lm (MIT) mlx_lm/tool_parsers @ v0.31.3
"""Tool-call formats: which one a model speaks, and how to read it.

A model's tool-call format is a property of the model, read from its chat
template the way upstream does (``mlx_vlm.tools.registry``: template markers →
parser module). Each format is a :class:`ToolFormat` — the start/end markers
that delimit one call and a parser for the text between them. Upstream parser
modules (``mlx_vlm.tools.parsers``, then ``mlx_lm.tool_parsers``) back every
format they cover; Yunshu adds only what upstream lacks:

- ``yunshu_json`` — the ``<tool_call>{"name", "arguments"}</tool_call>`` form
  Yunshu's injected tool prompt asks for (models without a template tool
  format, and forced ``tool_choice``). Tolerates ``parameters`` for
  ``arguments`` and string-encoded arguments.
- ``deepseek`` — DeepSeek V3/R1 ``<｜tool▁calls▁begin｜>`` blocks.
- ``json_message`` — a message that is nothing but a JSON call object
  (``{"name", "arguments" | "parameters"}``, optionally after Llama's
  ``<|python_tag|>``): Llama 3.x's native form, and what models without a
  marker format (Qwen3-Omni) emit when asked to call a tool.

:func:`tool_formats` gives an engine's formats in the order to try them (its
native format, then ``yunshu_json``, then ``json_message``);
:func:`parse_tool_output` extracts every
call and returns the text with the call spans removed; ``ToolCallStreamer``
(``tool_call_streamer.py``) does the same incrementally. Arguments are always a
JSON object string, typed with the request's tool schemas.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import re
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from .tool_arguments import (
    ArgumentObject,
    coerce_tool_calls,
    object_arguments,
    parser_tools,
)

logger = logging.getLogger(__name__)

# A parsed call: {"name": str, "arguments": JSON object string}.
Call = dict[str, str]


@dataclass(frozen=True)
class ToolFormat:
    """One tool-call format.

    ``start``/``end`` delimit a call; an empty ``end`` means the call runs to
    the end of its line (Mistral). ``whole`` formats have no start marker: the
    entire message is the call (Llama 3.x JSON). ``parse`` gets the text
    between the markers and the request's tools and returns the calls, or
    raises when the text is not a call in this format.
    """

    name: str
    start: str
    end: str
    parse: Callable[[str, Any], list[Call]]
    whole: bool = False
    # the call is only real once its end marker arrives (a length-cut tail is not parsed)
    close_required: bool = False
    whole_prefixes: tuple[str, ...] = ("{", "<|python_tag|>")
    alternate_ends: tuple[str, ...] = ()
    # the format's tool-result turn marker, when the model may emit it inside its reasoning (tool_thinking recovery)
    observation_token: str = ""
    # data a derived format carries for its grammar (``response_template``: the call's key names, the message header and close)
    meta: Any = field(default=None, compare=False)
    # how a call's end marker is searched for (resolved from ``_SPAN_RULES`` by name)
    span: SpanRule = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "span", _SPAN_RULES.get(self.name, _NO_RULE))


@dataclass(frozen=True)
class SpanRule:
    """Where an end marker does not count: inside a quoted string (``quote``:
    "string" or "pythonic"), or inside a raw parameter value (``raw_parameter``
    open/close markers). ``json_end``: no end marker, the call ends where its
    JSON value ends."""

    quote: str = ""
    raw_parameter: tuple[str, ...] = ()
    json_end: bool = False
    values: ValueGrammar | None = None
    # independently framed calls inside an outer envelope
    member: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValueGrammar:
    """How a format writes a raw (unescaped) argument value: ``open`` ... ``close``. The chat
    templates put the text in as it is, so a value may hold any of the format's own markers.

    ``after`` matches what can follow a ``close`` that really ends a value. ``call_close`` ends one
    call inside the block (empty when the block is the call)."""

    open: str
    close: str
    after: str
    call_close: str = ""
    # the text before a block's end marker when the last value is closed
    before_end: str = ""
    # the template writes each closer on its own line: on a cut, anything else is quoted text
    newline_closers: bool = True
    # a quoted delimiter that is both opener and closer: an open string is an odd count
    delimiter: str = ""
    # how the next call inside the same block begins
    call_start: str = ""


def _xml_grammar(
    open_: str,
    close: str,
    call_open: str,
    call_close: str,
    block_end: str,
    *,
    newline_closers: bool = True,
) -> ValueGrammar:
    c, cc, end = re.escape(close), re.escape(call_close), re.escape(block_end)
    partial = r"<[^<>\n]*\Z"
    last = rf"{cc}\s*(?:{call_open}|{end}|{partial}|\Z)" if call_close else end
    return ValueGrammar(
        open=open_,
        close=close,
        after=rf"\s*(?:{open_}|{last}|{partial}|\Z)",
        call_close=call_close,
        before_end=rf"{c}\s*{cc}\s*$" if call_close != block_end else rf"{c}\s*$",
        newline_closers=newline_closers,
        call_start=call_open.replace("\\", "").rstrip(),
    )


_MINIMAX_VALUES = _xml_grammar(
    r"<parameter name=[^>\n]*>",
    "</parameter>",
    "<invoke ",
    "</invoke>",
    "</minimax:tool_call>",
)
_ATEM_VALUES = _xml_grammar(
    r"<atem:parameter\b[^>\n]*>",
    "</atem:parameter>",
    "<atem:invoke",
    "</atem:invoke>",
    "</atem:function_calls>",
)
_DSML_VALUES = _xml_grammar(
    r"<｜DSML｜parameter [^>\n]*>",
    "</｜DSML｜parameter>",
    "<｜DSML｜invoke",
    "</｜DSML｜invoke>",
    "</｜DSML｜function_calls>",
)
_DSML_V4_VALUES = _xml_grammar(
    r"<｜DSML｜parameter [^>\n]*>",
    "</｜DSML｜parameter>",
    "<｜DSML｜invoke",
    "</｜DSML｜invoke>",
    "</｜DSML｜tool_calls>",
)
_GLM_VALUES = ValueGrammar(
    r"<arg_value>",
    "</arg_value>",
    after=r"\s*(?:<arg_key>|</tool_call>|<[^<>\n]*\Z|\Z)",
    before_end=r"</arg_value>\s*$",
)
_LONGCAT_VALUES = ValueGrammar(
    r"<longcat_arg_value>",
    "</longcat_arg_value>",
    after=r"\s*(?:<longcat_arg_key>|</longcat_tool_call>|<[^<>\n]*\Z|\Z)",
    before_end=r"</longcat_arg_value>\s*$",
)
_MINICPM_VALUES = _xml_grammar(
    r"<param name=[^>\n]*>",
    "</param>",
    "<function ",
    "</function>",
    "</function>",
)
_KIMI_K3_VALUES = _xml_grammar(
    r"<\|open\|>argument\b(?:(?!<\|sep\|>).)*<\|sep\|>",
    "<|close|>argument<|sep|>",
    r"<\|open\|>call",
    "<|close|>call<|sep|>",
    "<|close|>tools<|sep|>",
    newline_closers=False,
)
_GEMMA_VALUES = ValueGrammar(
    r'<\|"\|>',
    '<|"|>',
    # ':' because keys are quoted the same way
    after=r"\s*(?:[,}\]:]|<[^<>\n]*\Z|\Z)",
    before_end=r'<\|"\|>[\s\]}]*\}\s*$',
    delimiter='<|"|>',
)
_FUNCTION_GEMMA_VALUES = ValueGrammar(
    r"<escape>",
    "<escape>",
    after=r"\s*(?:[,}]|<[^<>\n]*\Z|\Z)",
    before_end=r"<escape>\s*\}\s*$",
    delimiter="<escape>",
)


_NO_RULE = SpanRule()
_DSML_PARAMETER = ("<｜DSML｜parameter ", "</｜DSML｜parameter>")
_SPAN_RULES: dict[str, SpanRule] = {
    "response_template": SpanRule(json_end=True),
    "template_probe": SpanRule(quote="string"),
    "template_probe_json": SpanRule(json_end=True),
    **{
        n: SpanRule(quote="string")
        for n in ("hermes", "yunshu_json", "harmony", "deepseek", "kimi_k2")
    },
    "kimi_k2": SpanRule(
        quote="string", member=("<|tool_call_begin|>", "<|tool_call_end|>")
    ),
    "deepseek": SpanRule(
        quote="string", member=("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>")
    ),
    "pythonic": SpanRule(quote="pythonic"),
    "glm47": SpanRule(
        raw_parameter=("<arg_value>", "</arg_value>"), values=_GLM_VALUES
    ),
    "deepseek_v32": SpanRule(raw_parameter=_DSML_PARAMETER, values=_DSML_VALUES),
    "deepseek_v4": SpanRule(raw_parameter=_DSML_PARAMETER, values=_DSML_V4_VALUES),
    "minimax_m2": SpanRule(values=_MINIMAX_VALUES),
    "atem": SpanRule(values=_ATEM_VALUES),
    "muse_spark": SpanRule(values=_ATEM_VALUES),
    "longcat": SpanRule(values=_LONGCAT_VALUES),
    "laguna": SpanRule(
        raw_parameter=("<arg_value>", "</arg_value>"), values=_GLM_VALUES
    ),
    "minicpm5": SpanRule(values=_MINICPM_VALUES),
    "kimi_k3": SpanRule(values=_KIMI_K3_VALUES),
    "gemma4": SpanRule(values=_GEMMA_VALUES),
    "function_gemma": SpanRule(values=_FUNCTION_GEMMA_VALUES),
    "mistral": SpanRule(json_end=True),
}


_GEMMA_Q = '<|"|>'


def _strip_key_delimiters(value: Any) -> Any:
    """Gemma 4 may wrap an argument key in its string delimiter (``<|"|>name<|"|>:...``); vLLM
    tests/tool_parsers/test_gemma4_tool_parser.py::test_delimited_keys_stripped. Strip it, recursively."""
    if isinstance(value, ArgumentObject):
        return ArgumentObject(
            [
                (key.replace(_GEMMA_Q, ""), _strip_key_delimiters(item))
                for key, item in value.pairs
            ]
        )
    if isinstance(value, dict):
        return {
            (
                k.replace(_GEMMA_Q, "") if isinstance(k, str) else k
            ): _strip_key_delimiters(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_strip_key_delimiters(v) for v in value]
    return value


def _call(name: Any, arguments: Any) -> Call:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("tool call without a name")
    if arguments is None:
        arguments = {}
    if isinstance(arguments, str):
        stripped = arguments.strip() or "{}"
        parsed = json.loads(stripped, object_pairs_hook=ArgumentObject)
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments are not an object")
        if "<|" in stripped:
            stripped = object_arguments(_strip_key_delimiters(parsed))
        return {"name": name.strip(), "arguments": stripped}
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments are not an object")
    return {
        "name": name.strip(),
        "arguments": object_arguments(_strip_key_delimiters(arguments)),
    }


def _calls_from(parsed: Any) -> list[Call]:
    items = parsed if isinstance(parsed, list) else [parsed]
    calls = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("tool call is not an object")
        if "function" in item and isinstance(item["function"], dict):
            item = item["function"]
        args = item.get("arguments", item.get("parameters"))
        calls.append(_call(item.get("name"), args))
    if not calls:
        raise ValueError("no tool call")
    return calls


# ── Upstream-backed formats ─────────────────────────────────────────────────


def _load_module(name: str):
    try:
        from mlx_vlm.tools import load_tool_module

        return load_tool_module(name)
    except (ImportError, ValueError):
        pass
    try:
        return importlib.import_module(f"mlx_lm.tool_parsers.{name}")
    except ImportError:
        return None


# readers that escape non-ASCII in the arguments, unlike every other format
_ESCAPES_NON_ASCII = frozenset({"gemma4"})


# readers of nested, namespaced elements: the namespace token is ordinary text to the model (not a
# special token), so a value can write it
_NAMESPACED = {"minimax_m3": "]<]minimax[>["}


def _check_elements(body: str, token: str, tools: Any) -> None:
    """Raise :class:`AmbiguousCallError` when a value wrote the elements' own marks: the reader
    would end the value there, or read what it quoted as structure."""
    quoted = re.escape(token)
    tag = re.compile(quoted + r"<(/?)([^\s<>/]+)[^<>]*>")
    if len(tag.findall(body)) != body.count(token):
        raise AmbiguousCallError("a namespace mark that opens no element")
    strings = {
        key
        for t in openai_tools(tools) or []
        for key, prop in (t["function"].get("parameters") or {})
        .get("properties", {})
        .items()
        if isinstance(prop, dict) and prop.get("type") == "string"
    }
    open_: list[tuple[str, set[str]]] = [("", set())]
    for found in tag.finditer(body):
        closing, name = found[1], found[2]
        if closing:
            if len(open_) == 1 or open_.pop()[0] != name:
                raise AmbiguousCallError("an element closed that was not open")
            continue
        parent, seen = open_[-1]
        if parent in strings:
            raise AmbiguousCallError("an element inside a text value")
        if name in strings and name in seen:
            raise AmbiguousCallError("the same text argument twice in one call")
        seen.add(name)
        open_.append((name, set()))
    if len(open_) != 1:
        raise AmbiguousCallError("an element left open")


def _upstream(name: str) -> ToolFormat | None:
    module = _load_module(name)
    if module is None:
        return None

    def parse(body: str, tools: Any) -> list[Call]:
        values = _SPAN_RULES.get(name, _NO_RULE).values
        if values and values.delimiter:
            return _families.delimited(body, tools, values.delimiter)
        body = _unwrap_doubled_braces(body)
        original_tools = tools
        if mark := _NAMESPACED.get(name):
            _check_elements(body, mark, original_tools)
        tools = parser_tools(tools)
        if "<function=" in body:
            return (
                coerce_tool_calls(
                    _parse_function_xml(module, body, tools),
                    original_tools,
                    raw_text_values=True,
                )
                or []
            )
        try:
            calls = _calls_from(module.parse_tool_call(body, tools))
            if name in _ESCAPES_NON_ASCII:
                calls = [
                    {
                        **c,
                        "arguments": json.dumps(
                            json.loads(c["arguments"]), ensure_ascii=False
                        ),
                    }
                    for c in calls
                ]
            return (
                coerce_tool_calls(
                    calls,
                    original_tools,
                    raw_text_values="<arg_key>" in body
                    and not body.lstrip().startswith(("{", "[")),
                )
                or []
            )
        except Exception:
            loose = _parse_loose_tag(body, tools)
            if loose:
                return (
                    coerce_tool_calls(loose, original_tools, raw_text_values=True) or []
                )
            raise

    return ToolFormat(
        name=name,
        start=module.tool_call_start,
        end=module.tool_call_end,
        parse=parse,
    )


# ── Tolerant readers for Qwen's <function=...> XML ──────────────────────────

_FUNCTION_SPAN = re.compile(
    r"<function=.*?(?:</function>|(?=<function=)|\Z)", re.DOTALL
)


_PARAM_TOKEN = re.compile(r"<parameter=|</parameter>")


def _close_parameters(text: str) -> str:
    """Insert the ``</parameter>`` a model dropped before the next ``<parameter=`` / ``</function>``
    (vLLM tests/tool_parsers/test_qwen3coder_tool_parser.py::test_extract_tool_calls_missing_closing_parameter_tag:
    ``<parameter=city>Dallas<parameter=state>TX</parameter>`` reads as two parameters, not one value)."""
    out: list[str] = []
    pos = 0
    opened = False
    for m in re.finditer(r"<parameter=|</parameter>|</function>", text):
        tok = m.group()
        if tok == "</parameter>":
            opened = False
        elif opened:
            out.append(text[pos : m.start()].rstrip() + "\n</parameter>\n")
            pos = m.start()
            opened = tok == "<parameter="
        else:
            opened = tok == "<parameter="
    out.append(text[pos:])
    return "".join(out)


_FUNCTION_OPEN = re.compile(r"<function=([^>\n]*)>")
_PARAM_NAMES = re.compile(r"<parameter=([^>\n]*)>")
_PARAM_OPEN = re.compile(r"\s*<parameter=([^>\n]*)>")
_VALUE_TOKEN = re.compile(r"<parameter=([^>\n]*)>|</parameter>")
# what follows a </parameter> that really closes a value
# (``<[\w/]*\Z``: the output stopped inside the next marker)
_AFTER_VALUE = re.compile(
    r"\s*(?:<parameter=|</function>\s*(?:<function=|</tool_call>|<[\w/]*\Z|\Z)|<[\w/]*\Z|\Z)"
)
_AFTER_LAST_VALUE = re.compile(r"\s*</function>\s*(?:<function=|<[\w/]*\Z|\Z)")
_BEFORE_EXAMPLE_PARAM = re.compile(r"(?:</parameter>|<function=[^>\n]*>)\s*$")
_VALUE_MARKS = (
    "</tool_call>",
    "</function>",
    "</parameter>",
    "<parameter=",
    "<function=",
)


def _value_end_counting_examples(
    body: str, start: int, declared: set[str]
) -> int | None:
    """:func:`_value_end` for a value that shows whole example calls: their openers and closers
    are counted."""
    depth, closers = 1, []
    boundary = False  # a declared parameter name opened before the value closed
    for token in _VALUE_TOKEN.finditer(body, start):
        if token[1] is not None:
            depth += 1
            # an opener in the middle of text ends a value whose closer was dropped; after a
            # closer or a <function=> header it belongs to a quoted example
            boundary = boundary or (
                token[1].strip() in declared
                and not _BEFORE_EXAMPLE_PARAM.search(body, start, token.start())
            )
        elif _AFTER_VALUE.match(body, token.end()):
            depth -= 1
            closers.append(token)
            if depth == 0:
                return token.start()
    if boundary:  # a dropped </parameter> before the next one of the tool's parameters
        return None
    # a lone <parameter=x> quoted in the value
    for token in closers:
        if _AFTER_LAST_VALUE.match(body, token.end()):
            return token.start()
    return None


def _value_end(body: str, start: int, declared: set[str]) -> int | None:
    """Where the value that opens at ``start`` ends: the first ``</parameter>`` that real structure
    follows. Openers inside it are text (nothing is nested), unless the value shows example calls.
    None when it has no closer of its own (the repair reader)."""
    for token in _VALUE_TOKEN.finditer(body, start):
        if _EXAMPLE_OPEN.search(body, start, token.start()):
            break
        if token[1] is not None:
            # the template starts a parameter on its own line: the closer before it was dropped
            if (
                token[1].strip() in declared
                and body[: token.start()].rstrip(" ").endswith("\n")
                and not _BEFORE_EXAMPLE_PARAM.search(body, start, token.start())
            ):
                return None
        elif _AFTER_VALUE.match(body, token.end()):
            return token.start()
    return _value_end_counting_examples(body, start, declared)


def _quoting_calls(module: Any, body: str, tools: Any) -> list[Call] | None:
    """The calls of a body whose values quote the format's own markers (a shell command, a file
    that shows the format), read value by value; None for every other body, which the upstream
    reader handles."""
    config_of = getattr(module, "_get_arguments_config", None)
    convert = getattr(module, "_convert_param_value", None)
    calls: list[Call] = []
    quoted = False
    at = 0
    while head := _FUNCTION_OPEN.search(body, at):
        name = head[1].strip()
        config = config_of(name, tools) if config_of else {}
        declared = set(config) | {
            p
            for t in tools or []
            if t.get("function", {}).get("name") == name
            for p in (t["function"].get("parameters") or {}).get("properties", {})
        }
        arguments: dict[str, Any] = {}
        at = head.end()
        while opened := _PARAM_OPEN.match(body, at):
            key = opened[1].strip()
            if key in arguments:
                raise ValueError("the same parameter twice in one call")
            # this parameter's own name, or one already read, quoted in the value is text: only a
            # parameter still to come can show that the closer was dropped
            end = _value_end(body, opened.end(), declared - {key} - set(arguments))
            if end is None:
                quoted_names = {
                    m[1].strip() for m in _PARAM_OPEN.finditer(body, opened.end())
                }
                if quoted_names & {key, *arguments}:
                    # the repair reader would split the value there: unreadable, never a half value
                    raise ValueError(
                        "a value quoting its own parameter has no clear end"
                    )
                return None
            value = body[opened.end() : end].removeprefix("\n").removesuffix("\n")
            quoted = quoted or any(m in value for m in _VALUE_MARKS)
            try:
                arguments[key] = convert(value, key, config) if convert else value
            except (ValueError, SyntaxError, TypeError):
                arguments[key] = value
            at = end + len("</parameter>")
        calls.append(_call(name, arguments))
    return calls if quoted else None


def _parse_function_xml(module: Any, body: str, tools: Any) -> list[Call]:
    """Read ``<function=name><parameter=k>v</parameter></function>`` calls.

    Upstream requires the body to end in ``</function>``. Models routinely
    drop it (``</parameter>`` then ``</tool_call>``), put several functions in
    one ``<tool_call>``, or emit a value that does not convert to its declared
    type. Each function span is closed and parsed on its own; a span whose
    typed conversion fails is read again with plain string values (the
    request-schema coercion downstream still types what it can)."""
    if quoting := _quoting_calls(module, body, tools):
        return quoting
    calls: list[Call] = []
    for span in _FUNCTION_SPAN.findall(body):
        names = _PARAM_NAMES.findall(span)
        if len(names) != len(set(names)):
            # a value split at a quoted opener: what it would run with is not what was written
            raise ValueError("the same parameter twice in one call")
        text = _close_parameters(span.rstrip())
        if not text.endswith("</function>"):
            text += "\n</function>"
        try:
            got = module.parse_tool_call(text, tools)
        except Exception:  # noqa: BLE001
            got = module.parse_tool_call(text, None)
        calls.extend(_calls_from(got))
    if not calls:
        raise ValueError("no <function=> call")
    return calls


_LOOSE_TAG = re.compile(
    r"\s*<(?:parameter=)?(?P<name>[\w.\-]+)>(?P<rest>.*)$", re.DOTALL
)
_LOOSE_PARAM = re.compile(
    r"<parameter=(?P<key>[\w.\-]+)(?P<sep>[\"'>:=\s]*)(?P<val>.*?)"
    r"(?:</parameter>|(?=<parameter=)|\Z)",
    re.DOTALL,
)


def _known_tools(tools: Any) -> set[str]:
    return {
        t["function"]["name"]
        for t in (tools or [])
        if isinstance(t.get("function"), dict)
    }


def _required_params(tools: Any, name: str) -> list[str]:
    """The ``required`` parameter names the request's tool ``name`` declares."""
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name") == name:
            req = (fn.get("parameters") or {}).get("required")
            return list(req) if isinstance(req, list) else []
    return []


def _parse_loose_tag(body: str, tools: Any) -> list[Call]:
    """``<Read><parameter=file_path": /x"}`` or ``<parameter=Edit><parameter=...``:
    a tool-named tag with garbled parameter syntax. Read only when the tag names
    a tool of the request, so ordinary markup is never taken for a call; quote
    and brace residue is trimmed only from values whose key was garbled."""
    m = _LOOSE_TAG.match(body)
    if not m or m.group("name") not in _known_tools(tools):
        return []
    args: dict[str, str] = {}
    for p in _LOOSE_PARAM.finditer(m.group("rest")):
        val = p.group("val")
        if '"' in p.group("sep"):
            val = val.strip().rstrip("}").strip().strip("\"'")
        args[p.group("key")] = val.strip("\n")
    return [_call(m.group("name"), args)] if args else []


_SPLIT_NAME = re.compile(r'"(?:function|name)"\s*:\s*"?(?P<name>[\w.\-]+)"?')
_SPLIT_ARGS = re.compile(r'"(?:arguments|parameters)"\s*:\s*')


def _parse_split_json(body: str, tools: Any) -> list[Call]:
    """``{"function": Read}`` then ``{"arguments": {...}}``, or a name with no
    arguments at all: the name and the arguments object are found wherever they
    sit. Only a name of one of the request's tools is accepted."""
    n = _SPLIT_NAME.search(body)
    if not n or n.group("name") not in _known_tools(tools):
        return []
    args: Any = {}
    a = _SPLIT_ARGS.search(body)
    if a:
        try:
            args, _ = json.JSONDecoder().raw_decode(body, a.end())
        except ValueError:
            return []
    elif _required_params(tools, n.group("name")):
        # No arguments at all (a span cut off after the name) for a tool that cannot run without
        # them: that is truncated markup, never a call with empty arguments.
        return []
    return [_call(n.group("name"), args)]


# ── Formats upstream lacks ──────────────────────────────────────────────────


def _unwrap_doubled_braces(body: str) -> str:
    """Repair the common small-model malformation of a JSON tool call.

    Small models copy a prompt-template's escaped braces and emit
    ``{{"name": ...}}`` (sometimes with a stray trailing ``)``). Try dropping the
    stray ``)`` and one brace layer; accept only a candidate that parses as JSON
    when the original does not."""
    t = body.strip()
    try:
        json.loads(t)
        return body
    except ValueError:
        pass
    if not t.startswith("{{"):
        return body
    core = t[:-1].rstrip() if t.endswith(")") else t
    for cand in (core[1:-1], core[1:], core):
        try:
            if isinstance(json.loads(cand), dict):
                return cand
        except ValueError:
            continue
    return body


_FUNCTION_ARGS_SLIP = re.compile(
    r'^\{\s*"(?:function|name)"\s*:\s*"(?P<name>[^"]+)"\s*[:,]\s*'
    r'"(?P<key>arguments|parameters)"\s*:\s*(?P<args>.*)$',
    re.DOTALL,
)
_FENCE = "```"


def _fence_inner(text: str, start: int) -> str | None:
    """The text between an opening fence at ``start`` (after an optional ``json``) and the first closing fence after it, stripped.

    The patterns ``` ```(?:json)?\\s*(.*?)\\s*``` ``` gave the same inner text, but a whitespace run inside the body let the lazy
    group and the two ``\\s*`` split it every way: a fenced body of 800 spaces took 0.14 s, cubic in the run."""
    at = start + len(_FENCE)
    if text.startswith("json", at):
        at += 4
    close = text.find(_FENCE, at)
    return None if close < 0 else text[at:close].strip()


def _json_fence(text: str) -> str | None:
    """The inner text of a body that is one code fence, else None (``text`` is already stripped)."""
    if not (text.startswith(_FENCE) and text.endswith(_FENCE)) or len(text) < 2 * len(
        _FENCE
    ):
        return None
    at = len(_FENCE) + (
        4 if text.startswith("json", len(_FENCE)) and len(text) >= 10 else 0
    )
    return text[at : len(text) - len(_FENCE)].strip()


def _json_candidates(body: str):
    """The body, then the repairs of the malformations models produce: a code
    fence, ``{"function": "f": "arguments": {...}}`` (a key/value slip for
    ``{"name": "f", "arguments": {...}}``) and missing closing braces."""
    text = _unwrap_doubled_braces(body).strip()
    fenced = _json_fence(text)
    if fenced is not None:
        text = fenced
    yield text
    slip = _FUNCTION_ARGS_SLIP.match(text)
    head = ""
    if slip:
        name, args = json.dumps(slip.group("name")), slip.group("args").rstrip()
        head = f'{{"name": {name}, "arguments": {args}'
        yield head
    for extra in ("}", "}}"):
        yield text + extra
        if slip:
            yield head + extra


def _parse_yunshu_json(body: str, tools: Any) -> list[Call]:
    decoder = json.JSONDecoder(object_pairs_hook=ArgumentObject)
    last: Exception = ValueError("empty tool call")
    for cand in _json_candidates(body):
        try:
            # raw_decode: tolerate junk after the object (a stray ``)``).
            obj, _end = decoder.raw_decode(cand)
            return _calls_from(obj)
        except Exception as exc:  # noqa: BLE001
            last = exc
    split = _parse_split_json(body, tools)
    if split:
        return split
    raise last


INJECTED_JSON = ToolFormat(
    name="yunshu_json",
    start="<tool_call>",
    end="</tool_call>",
    parse=_parse_yunshu_json,
)

_DS_CALL = re.compile(
    r"<｜tool▁call▁begin｜>(?P<head>.*?)<｜tool▁sep｜>(?P<rest>.*?)<｜tool▁call▁end｜>",
    re.DOTALL,
)


def _parse_deepseek(body: str, _tools: Any) -> list[Call]:
    calls = []
    for m in _DS_CALL.finditer(body):
        head, rest = m.group("head").strip(), m.group("rest")
        if head in ("", "function"):
            # R1 / V3: ``function<sep>name\n```json\n{...}\n```.``
            name, _, rest = rest.strip().partition("\n")
        else:
            name = head  # V3.1: ``name<sep>{...}``
        opening = rest.find(_FENCE)
        fenced = None if opening < 0 else _fence_inner(rest, opening)
        args = (fenced if fenced is not None else rest).strip() or "{}"
        name = name.strip().removeprefix("functions.")
        calls.append(_call(name, args))
    if not calls:
        raise ValueError("no DeepSeek tool call")
    return calls


DEEPSEEK = ToolFormat(
    name="deepseek",
    start="<｜tool▁calls▁begin｜>",
    end="<｜tool▁calls▁end｜>",
    parse=_parse_deepseek,
)


def _parse_json_message(body: str, _tools: Any) -> list[Call]:
    text = body.strip().removeprefix("<|python_tag|>").strip()
    if not text.startswith("{"):
        raise ValueError("not a JSON call message")
    decoder = json.JSONDecoder()
    calls, i = [], 0
    while i < len(text):
        obj, i = decoder.raw_decode(text, i)
        calls.extend(_calls_from(obj))
        while i < len(text) and text[i] in " \n\t;":
            i += 1
    return calls


JSON_MESSAGE = ToolFormat(
    name="json_message",
    start="",
    end="",
    parse=_parse_json_message,
    whole=True,
)


def _parse_deepseek_v4(body: str) -> list[Call]:
    from .arch.generic.deepseek_v4_chat import parse_calls

    return parse_calls(body)


def _parse_dsml_v4(body: str, tools) -> list[Call]:
    """Official encoder grammar first; the compact single-line form falls back."""
    try:
        return _parse_deepseek_v4(body)
    except Exception:
        return _families.dsml(body, tools)


# Native formats do not depend on the installed MLX parser registry.
from . import tool_family_parsers as _families

HERMES = ToolFormat("hermes", "<tool_call>", "</tool_call>", _parse_yunshu_json)
LLAMA_JSON = ToolFormat("llama3_json", "", "", _parse_json_message, whole=True)
PYTHONIC = ToolFormat(
    "llama3_pythonic",
    "",
    "",
    _families.pythonic,
    whole=True,
    whole_prefixes=("[", "<|python_tag|>"),
)
PYTHONIC_TAGGED = ToolFormat(
    "pythonic", "<|tool_call_start|>", "<|tool_call_end|>", _families.pythonic
)
GLM = ToolFormat(
    "glm47",
    "<tool_call>",
    "</tool_call>",
    _families.glm,
    close_required=True,
    observation_token="<|observation|>",
)
MISTRAL = ToolFormat("mistral", "[TOOL_CALLS]", "", _families.mistral)
KIMI = ToolFormat(
    "kimi_k2",
    "<|tool_calls_section_begin|>",
    "<|tool_calls_section_end|>",
    _families.kimi,
)
HARMONY = ToolFormat(
    "harmony",
    "<|start|>assistant",
    "<|call|>",
    _families.harmony,
    alternate_ends=("<|end|>", "<|return|>"),
)
HARMONY_SUFFIX = ToolFormat(
    "harmony_suffix",
    "",
    "",
    _families.harmony,
    whole=True,
    whole_prefixes=("to=", "<|channel|>"),
)
# Phi-4-mini: <|tool_call|>[{"name": ..., "arguments": {...}}]<|/tool_call|> (a JSON list, like Mistral's)
# the formats whose arguments are the model's own JSON text, passed through unchanged
VERBATIM_JSON = (MISTRAL, KIMI, HARMONY)
PHI = ToolFormat("phi4_mini", "<|tool_call|>", "<|/tool_call|>", _families.phi)
DSML = ToolFormat(
    "deepseek_v32",
    "<｜DSML｜function_calls>",
    "</｜DSML｜function_calls>",
    _families.dsml,
)
DSML_V4 = ToolFormat(
    "deepseek_v4",
    "<｜DSML｜tool_calls>",
    "</｜DSML｜tool_calls>",
    _parse_dsml_v4,
)

# Chat-template markers for the Yunshu-owned formats (upstream's registry
# decides everything else).
_OWN_TEMPLATE_MARKERS: tuple[tuple[str, ToolFormat], ...] = (
    ("<|tool_call_start|>", PYTHONIC_TAGGED),
    ("<|tool_call|>", PHI),
    ("<｜DSML｜tool_calls>", DSML_V4),
    ("<｜DSML｜function_calls>", DSML),
    ("<｜tool▁calls▁begin｜>", DEEPSEEK),
    ("<|tool_calls_section_begin|>", KIMI),
    ("<|call|>", HARMONY),
    ("[TOOL_CALLS]", MISTRAL),
    ("<arg_key>", GLM),
    ("<|python_tag|>", LLAMA_JSON),
)

_FALLBACK: tuple[ToolFormat, ...] = (INJECTED_JSON, JSON_MESSAGE)


def fallback_formats() -> tuple[ToolFormat, ...]:
    """Formats for a model whose template has no tool-call format."""
    return _FALLBACK


# ── Detection ───────────────────────────────────────────────────────────────


def _template_text(tokenizer: Any) -> str | None:
    template = getattr(tokenizer, "chat_template", None)
    try:
        from mlx_vlm.tools.registry import _template_text as upstream_text

        return upstream_text(template)
    except ImportError:  # pragma: no cover - mlx-vlm is a dependency
        return template if isinstance(template, str) else None


# markers that contain ``<tool_call>`` but open a different (XML) body: mlx-vlm's registry knows these
_CONTAINS_HERMES_MARKER = ("]<]minimax[>[",)


def native_format(tokenizer: Any) -> ToolFormat | None:
    """The tool-call format a tokenizer's chat template teaches the model, or
    None when the template has no tool-call format."""
    text = _template_text(tokenizer)
    if not text:
        return None
    # Llama's JSON and Python templates often have no call marker at all.
    if "<|start_header_id|>" in text:
        if "python list" in text.lower() or re.search(
            r"tool_call\.name\s*\+\s*['\"]\(", text
        ):
            return PYTHONIC
        if "parameters" in text and (
            "function call" in text.lower() or "tool_call" in text
        ):
            return LLAMA_JSON
    if "<|python_tag|>" in text and (
        "pythonic" in text.lower() or "[" in text and "parameters" not in text
    ):
        return PYTHONIC
    for marker, fmt in _OWN_TEMPLATE_MARKERS:
        if marker in text:
            return fmt
    if (
        "<tool_call>" in text
        and not any(marker in text for marker in _CONTAINS_HERMES_MARKER)
        and "<function=" not in text
        and ("arguments" in text or "arg_value" in text or "parameters" in text)
    ):
        if "arg_value" in text or "tool.name" in text and '"name"' not in text:
            return GLM
        return HERMES
    name = None
    try:
        from mlx_vlm.tools.registry import _infer_tool_parser

        name = _infer_tool_parser(text)
    except ImportError:  # pragma: no cover
        pass
    if name is None:
        try:
            from mlx_lm.tokenizer_utils import _infer_tool_parser as lm_infer

            name = lm_infer(tokenizer)
        except (ImportError, AttributeError):  # pragma: no cover
            name = None
    if name is None or name == "json_tools":
        # json_tools is the same shape Yunshu's injected prompt uses.
        return None
    return _upstream(name)


_PROBE_NAME = "zq_probe_fn"
_PROBE_VALUE = "zq_probe_val"
_PROBE_ANCHOR = "zq_probe_reply"


def probe_format(tokenizer: Any) -> ToolFormat | None:
    """The tool-call format of a chat template no table knows, read from the template itself: render an assistant turn that calls
    ``zq_probe_fn(city="zq_probe_val")`` and one that does not, and take what the call adds. Supported: a JSON object holding the function
    name and an arguments object between fixed start / end text (``<tool_call>{...}</tool_call>`` and its relatives); anything else (the name
    inside the markers, XML or Python-style arguments) is None, so the caller keeps its unconstrained fallback and says so."""
    if tokenizer is None or not getattr(tokenizer, "chat_template", None):
        return None
    cached = getattr(tokenizer, "_yunshu_tool_probe", None)
    if cached is not None:  # False: probed, nothing readable
        return cached or None
    found = _probe_format(tokenizer)
    # a tokenizer that refuses attributes is probed again next time
    with contextlib.suppress(Exception):
        tokenizer._yunshu_tool_probe = found if found is not None else False
    return found


def _probe_format(tokenizer: Any) -> ToolFormat | None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": _PROBE_NAME,
                "description": "probe",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    user = [{"role": "user", "content": "probe question"}]
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": _PROBE_NAME, "arguments": {"city": _PROBE_VALUE}},
    }
    try:
        plain = tokenizer.apply_chat_template(
            [*user, {"role": "assistant", "content": _PROBE_ANCHOR}],
            tokenize=False,
            tools=tools,
        )
        called = tokenizer.apply_chat_template(
            [
                *user,
                {"role": "assistant", "content": _PROBE_ANCHOR, "tool_calls": [call]},
            ],
            tokenize=False,
            tools=tools,
        )
    except Exception:  # noqa: BLE001 - a template that cannot render a call has nothing to read
        return None
    if isinstance(plain, list):
        plain = plain[0]
    if isinstance(called, list):
        called = called[0]
    if (
        not isinstance(plain, str)
        or not isinstance(called, str)
        or _PROBE_NAME not in called
    ):
        return None
    # the call is what follows the reply text the template renders for both turns (anchored on it, so a marker that shares its first
    # characters with the turn's closing text is not cut), up to the turn's own closing text
    anchor = called.find(_PROBE_ANCHOR)
    plain_tail = (
        plain[plain.find(_PROBE_ANCHOR) + len(_PROBE_ANCHOR) :]
        if _PROBE_ANCHOR in plain
        else ""
    )
    if anchor < 0 or _PROBE_ANCHOR not in plain:
        return None
    after = called[anchor + len(_PROBE_ANCHOR) :]
    middle = (
        after[: len(after) - len(plain_tail)]
        if plain_tail and after.endswith(plain_tail)
        else after
    )
    name_at = middle.find(_PROBE_NAME)
    if name_at < 0:
        return None
    # the JSON object around the name: the nearest "{" before it whose balanced value parses and holds the name and the argument
    for open_at in range(name_at, -1, -1):
        if middle[open_at] != "{":
            continue
        try:
            value, length = json.JSONDecoder().raw_decode(middle[open_at:])
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        name_key = next((k for k, v in value.items() if v == _PROBE_NAME), None)
        args_key = next(
            (
                k
                for k, v in value.items()
                if isinstance(v, dict) and _PROBE_VALUE in json.dumps(v)
            ),
            None,
        )
        if name_key is None or args_key is None:
            continue
        start, end = middle[:open_at].strip(), middle[open_at + length :].strip()
        if not start or _PROBE_NAME in start or _PROBE_NAME in end:
            return None

        def parse(
            body: str, _tools: Any, name_key: str = name_key, args_key: str = args_key
        ) -> list[Call]:
            obj, _ = json.JSONDecoder().raw_decode(body.lstrip())
            args = obj[args_key]
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(obj[name_key], str) or not isinstance(args, dict):
                raise ValueError("not a function call")
            return [_call(obj[name_key], args)]

        return ToolFormat(
            "template_probe" if end else "template_probe_json", start, end, parse
        )
    return None


def _placeholder_path(value: Any) -> list[str] | None:
    """``"{content.args}"`` -> ["args"] (the path below ``content``); None for anything else."""
    if isinstance(value, str) and value.startswith("{content.") and value.endswith("}"):
        return value[len("{content.") : -1].split(".")
    return None


def template_format(tokenizer: Any) -> ToolFormat | None:
    """The tool-call format the checkpoint's own ``response_template`` declares (a JSON call body after a kind marker, mapped onto a
    function call by the template's transform), or None. It states exactly what the model writes, so it outranks a guess from the chat
    template's text."""
    from .chat_profile import for_tokenizer

    syntax = for_tokenizer(tokenizer).tool_syntax
    if syntax is None:
        return None
    function = (
        syntax.transform.get("function") if isinstance(syntax.transform, dict) else None
    )
    name_path = _placeholder_path((function or {}).get("name"))
    args_path = _placeholder_path((function or {}).get("arguments"))
    if not name_path or not args_path:
        return None

    def dig(obj: Any, path: list[str]) -> Any:
        for key in path:
            obj = obj[key]
        return obj

    def parse(body: str, _tools: Any) -> list[Call]:
        value, _end = json.JSONDecoder().raw_decode(body.lstrip())
        name = dig(value, name_path)
        if not isinstance(name, str):
            raise ValueError("no function name in the tool call")
        args = dig(value, args_path)
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            raise ValueError("tool call arguments must be an object")
        return [_call(name, args)]

    frame = for_tokenizer(tokenizer).frame
    meta = {
        "name_key": name_path[-1],
        "args_key": args_path[-1],
        "header": frame.header if frame else None,
        "close": frame.close if frame else None,
    }
    return ToolFormat("response_template", syntax.start, "", parse, meta=meta)


def formats_for_tokenizer(tokenizer: Any) -> tuple[ToolFormat, ...]:
    """The formats to try, in order: the model's native format, the
    ``yunshu_json`` form the injected tool prompt asks for, and a bare JSON
    call message."""
    native = None
    if tokenizer is not None:
        try:
            native = template_format(tokenizer)
        except Exception:  # noqa: BLE001 - a malformed response_template leaves the guess from the chat template
            logger.debug("response_template tool format unavailable", exc_info=True)
        native = native or native_format(tokenizer)
        if native is None:
            # no table, no response_template, no mlx-vlm parser: what the template itself writes for a call
            try:
                native = probe_format(tokenizer)
            except Exception:  # noqa: BLE001
                native = None
            if native is not None:
                logger.info(
                    "Tool-call format read from the chat template: %s ... %s",
                    native.start,
                    native.end or "(JSON end)",
                )
    if native is HARMONY:
        return (native, HARMONY_SUFFIX, *_FALLBACK)
    return (native, *_FALLBACK) if native is not None else _FALLBACK


def _engine_tokenizer(engine: Any) -> Any:
    for attr in ("_processor", "processor"):
        proc = getattr(engine, attr, None)
        tok = getattr(proc, "tokenizer", None)
        if tok is not None and getattr(tok, "chat_template", None):
            return tok
        if proc is not None and getattr(proc, "chat_template", None):
            return proc
    for attr in ("_tokenizer", "tokenizer"):
        tok = getattr(engine, attr, None)
        if tok is not None:
            return tok
    return None


def tool_formats(engine: Any) -> tuple[ToolFormat, ...]:
    """The tool-call formats of the model an engine serves (cached on it)."""
    if engine is None:
        return _FALLBACK
    cached = getattr(engine, "_yunshu_tool_formats", None)
    if cached is not None:
        return cached
    try:
        formats = formats_for_tokenizer(_engine_tokenizer(engine))
    except Exception:
        logger.debug("tool format detection failed", exc_info=True)
        formats = _FALLBACK
    with contextlib.suppress(Exception):  # slotted / frozen engines
        engine._yunshu_tool_formats = formats
    return formats


# ── Extraction ──────────────────────────────────────────────────────────────


def openai_tools(tools: Any) -> list[dict] | None:
    """Request tools as OpenAI chat dicts (what upstream parsers read for
    schema-typed values): chat pydantic models, Responses' flat entries and
    Anthropic's ``input_schema`` tools all map to ``{"type": "function",
    "function": {"name", "parameters"}}``."""
    if not tools:
        return None
    out = []
    for tool in tools:
        if hasattr(tool, "model_dump"):
            tool = tool.model_dump()
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not isinstance(name, str):
            continue
        params = fn.get("parameters") or fn.get("input_schema") or {}
        out.append(
            {"type": "function", "function": {"name": name, "parameters": params}}
        )
    return out or None


def _scan_string(
    text: str, i: int, quote: str, stop: int, *, pythonic: bool = False
) -> tuple[int, str]:
    """Advance the string scan over ``text[i:stop]`` from the state ``(i, quote)`` (``quote`` is the open
    string's delimiter, empty outside a string). The scan is a left-to-right machine, so resuming from the
    returned state over a longer ``stop`` equals scanning the longer text from the start."""
    while i < stop:
        if quote:
            if text[i] == "\\":
                i += 2
                continue
            if text.startswith(quote, i, stop):
                i += len(quote)
                quote = ""
                continue
        elif text[i] == '"' or pythonic and text[i] == "'":
            quote = text[i]
            if pythonic and text.startswith(quote * 3, i, stop):
                quote *= 3
            i += len(quote)
            continue
        i += 1
    return i, quote


def _inside_string(text: str, *, pythonic: bool = False) -> bool:
    """Whether a potential closing marker is inside JSON/Python string data."""
    return bool(_scan_string(text, 0, "", len(text), pythonic=pythonic)[1])


# the closers that end a value: on their own lines as Qwen's template writes them, or directly in
# sequence. A closing marker anywhere else is part of the value.
_STRUCTURAL_END = re.compile(r"</parameter>\s*</function>\s*$")
_TOOL_CALL_OPEN = "<tool_call>"
# a whole example call quoted in a value
_EXAMPLE_OPEN = re.compile(r"<tool_call>\s*<function=")
_EXAMPLE_CLOSE = re.compile(r"</function>\s*</tool_call>")
_CLOSER_BEFORE = re.compile(r"</(?:parameter|function)>\s*$")


def _in_xml_value(text: str, body_start: int, idx: int) -> bool | None:
    """Whether the ``</tool_call>`` at ``idx`` is text inside a ``<parameter=`` value (Qwen XML).
    None: not decidable until more text arrives."""
    before = text[body_start:idx]
    if not before.lstrip().startswith("<function="):
        return False
    opener = before.rfind("<parameter=")
    if opener < 0:
        return False
    # an example call quoted in the value is still open: this closes the example
    if len(_EXAMPLE_OPEN.findall(before)) > len(_EXAMPLE_CLOSE.findall(before)):
        return True
    if _STRUCTURAL_END.search(before, opener):
        return False
    after = text[idx + len("</tool_call>") :].lstrip()
    if after.startswith(_TOOL_CALL_OPEN):
        if _CLOSER_BEFORE.search(before):
            return False
        # both closers missing: over when the next call really is a call
        rest = after[len(_TOOL_CALL_OPEN) :].lstrip()
        if rest.startswith("<function="):
            return False
        return None if "<function=".startswith(rest) else True
    return None if _TOOL_CALL_OPEN.startswith(after) else True


# ── Values that quote their format's markers ────────────────────────────────


# a ``lost`` entry: a call whose text cannot be told from its markup. Nothing after it in the
# reply is trusted (it may be a call quoted inside one of its values).
AMBIGUOUS = "ambiguous"
# a ``lost`` entry: a readable call of a tool the request did not declare (filtered, not lost)
UNDECLARED = "undeclared_tool"


class AmbiguousCallError(ValueError):
    """A call whose values cannot be told from its markup. It is dropped: a shortened value
    must never run."""


def _value_close(body: str, start: int, grammar: ValueGrammar) -> int | None:
    """Where the value that opens at ``start`` ends: the first closer that real structure follows.
    Openers inside it are text (nothing is nested); where this is wrong, the closers left over
    make the call ambiguous (:func:`_quoted_values`)."""
    after = re.compile(grammar.after)
    for found in re.compile(re.escape(grammar.close)).finditer(body, start):
        if after.match(body, found.end()):
            return found.start()
    return None


_PARAMETER_NAME = re.compile(r'\b(?:name|key)="?([^">\s]+)')
_PARAMETER_KEY = re.compile(r"arg_key>([^<]*)</[\w]*arg_key>\s*$")
_OBJECT_KEY = re.compile(r"([\w-]+):\s*$")


def _quoted_values(
    body: str, grammar: ValueGrammar, *, check_duplicates: bool = True
) -> list[tuple[int, int, str]]:
    """``(start, end, open tag)`` of the values that hold a marker. Raises :class:`AmbiguousCallError`
    when what is left after the values still has a delimiter in it."""
    if body.lstrip().startswith(("{", "[")):
        return []  # a JSON call: its strings are escaped
    opener = re.compile(grammar.open)
    marks = [grammar.close, grammar.call_close]
    spans: list[tuple[int, int, str]] = []
    rest: list[str] = []
    at = 0
    names: set[str] = set()
    while found := opener.search(body, at):
        if grammar.call_close and grammar.call_close in body[at : found.start()]:
            names = set()
        before = body[at : found.start()]
        if grammar.delimiter and before.rstrip()[-1:] not in (":", "{", "[", ","):
            raise AmbiguousCallError("a quote where no value can start")
        named = (
            None
            if grammar.delimiter
            else _PARAMETER_NAME.search(found[0]) or _PARAMETER_KEY.search(before)
        )
        if named:
            if check_duplicates and named[1] in names:
                raise AmbiguousCallError("the same parameter twice in one call")
            names.add(named[1])
        end = _value_close(body, found.end(), grammar)
        if end is None:
            raise AmbiguousCallError("a value without a clear end")
        value = body[found.end() : end]
        # a delimited value stands behind a key, is one (``"name":``) or sits in an array
        if grammar.delimiter and not (
            before.rstrip().endswith(":")
            or body.startswith(":", end + len(grammar.close))
            or "[" in body[: found.start()]
        ):
            raise AmbiguousCallError("a quote where no value can start")
        if any(m and m in value for m in marks) or opener.search(value):
            spans.append((found.end(), end, found[0]))
        rest.append(body[at : found.start()])
        at = end + len(grammar.close)
    rest.append(body[at:])
    if grammar.close in "".join(rest):
        raise AmbiguousCallError("a closing marker outside its value")
    return spans


def _typed(value: str, key: str, name: str, tools: Any, tag: str) -> Any:
    """A quoted value as the argument it is: text, unless the tool or the tag says otherwise."""
    declared = None
    for t in openai_tools(tools) or []:
        if t["function"]["name"] == name:
            prop = (t["function"].get("parameters") or {}).get("properties", {})
            declared = (prop.get(key) or {}).get("type")
    if 'string="false"' in tag or declared not in (None, "string"):
        with contextlib.suppress(ValueError):
            return json.loads(value)
    return value


def _read_call(fmt: ToolFormat, body: str, tools: Any) -> list[Call]:
    """``fmt.parse``, with every value that quotes the format's markers kept out of the parser's
    way and put back byte for byte."""
    grammar = fmt.span.values
    spans = _quoted_values(body, grammar) if grammar else []
    if not spans:
        return _declared_keys(fmt.parse(body, tools), grammar, tools)
    nonce = "yq"
    while nonce in body:
        nonce += "q"
    hidden: list[str] = []
    values: dict[str, tuple[str, str]] = {}
    at = 0
    for i, (start, end, tag) in enumerate(spans):
        key = f"{nonce}{i}{nonce}"
        values[key] = (body[start:end], tag)
        hidden.append(body[at:start])
        hidden.append(json.dumps(key) if 'string="false"' in tag else key)
        at = end
    hidden.append(body[at:])
    calls = fmt.parse("".join(hidden), tools)

    def restore(node: Any, name: str, key: str) -> Any:
        if isinstance(node, str):
            if node in values:
                return _typed(values[node][0], key, name, tools, values[node][1])
            for placed, (value, _tag) in values.items():
                node = node.replace(placed, value)
            return node
        if isinstance(node, ArgumentObject):
            return ArgumentObject([(k, restore(v, name, k)) for k, v in node.pairs])
        if isinstance(node, dict):
            return {k: restore(v, name, k) for k, v in node.items()}
        if isinstance(node, list):
            return [restore(v, name, key) for v in node]
        return node

    restored = [
        {
            "name": c["name"],
            "arguments": object_arguments(
                restore(
                    json.loads(c["arguments"], object_pairs_hook=ArgumentObject),
                    c["name"],
                    "",
                )
            ),
        }
        for c in calls
    ]
    return _declared_keys(restored, grammar, tools)


def _declared_keys(
    calls: list[Call], grammar: ValueGrammar | None, tools: Any
) -> list[Call]:
    """Where a value's quote is its own delimiter (Gemma), a value cut at a quoted one spills
    into keys nobody declared: such a call is dropped."""
    if grammar is None or not grammar.delimiter:
        return calls
    for call in calls:
        for t in openai_tools(tools) or []:
            schema = t["function"].get("parameters") or {}
            props = schema.get("properties")
            if (
                t["function"]["name"] == call["name"]
                and props
                and not schema.get("additionalProperties")
                and set(json.loads(call["arguments"])) - set(props)
            ):
                raise AmbiguousCallError("an argument the tool does not declare")
    return calls


def _marker_in_value(before: str, grammar: ValueGrammar) -> bool:
    """Whether the block end marker after ``before`` is text inside a value that is still open."""
    if not re.search(grammar.open, before):
        return False
    if grammar.delimiter:  # the block ends after the object closes, with no string open
        if not before.rstrip().endswith("}"):
            return True
        if before.count(grammar.delimiter) % 2 == 0:
            return False
        # A literal delimiter inside a string makes parity odd even when all values
        # are closed. Resolve the strings, including when the last argument is numeric.
        opener = re.compile(grammar.open)
        at = 0
        while found := opener.search(before, at):
            end = _value_close(before, found.end(), grammar)
            if end is None:
                return True
            at = end + len(grammar.close)
        return False
    return not re.search(grammar.before_end, before)


def _span_end(
    text: str, fmt: ToolFormat, body_start: int, memo: dict | None = None
) -> tuple[int, int] | None:
    """(body_end, span_end) of a call whose body starts at ``body_start``, or
    None when its end marker has not arrived yet.

    ``memo`` (the streamer's, valid while ``text`` only grows at the end and ``body_start`` stays) keeps per
    end marker where the search resumes (an occurrence inside a string stays inside it) and the string-scan
    state at that point, so a token costs the new text, not a rescan of the whole open call."""
    if fmt.end:
        ends = []
        for marker in (fmt.end, *fmt.alternate_ends):
            key = (fmt.name, marker, body_start)
            st = memo.get(key) if memo is not None else None
            if st is None:
                # search from, scan position, scan quote
                st = [body_start, body_start, ""]
                if memo is not None:
                    memo[key] = st
            idx = text.find(marker, st[0])
            while idx >= 0:
                quoted = False
                rule = fmt.span
                if rule.quote:
                    st[1], st[2] = _scan_string(
                        text, st[1], st[2], idx, pythonic=rule.quote == "pythonic"
                    )
                    quoted = bool(st[2])
                if marker == "</tool_call>" and not quoted:
                    inside = _in_xml_value(text, body_start, idx)
                    if inside is None:
                        break  # what follows decides: look again with more text
                    quoted = inside
                if rule.values and not rule.raw_parameter and not quoted:
                    quoted = _marker_in_value(text[body_start:idx], rule.values)
                if rule.raw_parameter:
                    prefix = text[body_start:idx]
                    quoted = prefix.rfind(rule.raw_parameter[0]) > prefix.rfind(
                        rule.raw_parameter[1]
                    )
                if not quoted:
                    ends.append((idx, marker))
                    break
                st[0] = idx + len(marker)
                idx = text.find(marker, st[0])
            # no occurrence starts before the last len(marker) - 1 chars: resume there
            if idx < 0:
                st[0] = max(st[0], len(text) - len(marker) + 1)
        if not ends:
            return None
        idx, marker = min(ends)
        return idx, idx + len(marker)
    if fmt.span.json_end:
        body = text[body_start:]
        args_at = -1 if body.lstrip().startswith(("[", "{")) else body.find("[ARGS]")
        offset = args_at + len("[ARGS]") if args_at >= 0 else 0
        leading = len(body[offset:]) - len(body[offset:].lstrip())
        offset += leading
        try:
            _, size = json.JSONDecoder().raw_decode(body, offset)
        except (ValueError, RecursionError):
            return None
        return body_start + size, body_start + size
    idx = text.find("\n", body_start)
    return None if idx < 0 else (idx, idx + 1)


def next_start(text: str, formats: Sequence[ToolFormat], pos: int = 0):
    """Earliest start marker at or after ``pos``: (index, marker, formats that
    open with it) or None."""
    best = None
    for fmt in formats:
        if fmt.whole or not fmt.start:
            continue
        i = text.find(fmt.start, pos)
        if i < 0:
            continue
        if (
            best is None
            or i < best[0]
            or (i == best[0] and len(fmt.start) > len(best[1]))
        ):
            best = (i, fmt.start)
    if best is None:
        return None
    group = [f for f in formats if f.start == best[1] and not f.whole]
    return best[0], best[1], group


_CALL_LOOK = re.compile(r"\s*(?:<function=|<parameter=|<\w+>|[\[{])")


# ── Unfinished calls ────────────────────────────────────────────────────────

# Finish reasons that are the model's own ending. Anything else (length, timeout,
# memory limit, cancel, error, none at all) cut the output.
_OWN_STOP = ("stop", "tool_calls")
# a cut that the wire reports as "out of tokens"
TRUNCATED_REASONS = ("length", "timeout", "memory_limit", "memory_exceeded")


def output_was_cut(finish_reason: str | None, matched_stop: str | None = None) -> bool:
    """Whether generation ended anywhere but where the model ended it (a matched client stop
    string also cuts whatever call was open)."""
    return bool(matched_stop) or finish_reason not in _OWN_STOP


# (opener, closer) of a raw parameter value
_VALUE_MARKERS = (
    (re.compile(r"<parameter[=\s]"), "</parameter>"),
    (re.compile(r"<｜DSML｜parameter "), "</｜DSML｜parameter>"),
    (re.compile(r"<arg_value>"), "</arg_value>"),
    (re.compile(r"<longcat_arg_value>"), "</longcat_arg_value>"),
    (re.compile(r"<atem:parameter\b"), "</atem:parameter>"),
    (re.compile(r"<param "), "</param>"),
    (re.compile(r"<\|open\|>argument"), "<|close|>argument<|sep|>"),
    (re.compile(r"<\|open\|>json"), "<|close|>json<|sep|>"),
)
_FUNCTION_DONE = re.compile(
    r"(?:\n</parameter>\s*|</parameter>\n\s*|<function=[^>\n]*>\s*)</function>$"
)
_BLOCK_CLOSERS = (
    "</function>",
    "</invoke>",
    "</｜DSML｜invoke>",
    "</atem:invoke>",
    "<|close|>call<|sep|>",
)
_UNIT_CLOSERS = (*_BLOCK_CLOSERS, "<|tool_call_end|>", "<｜tool▁call▁end｜>")


def _open_value(body: str) -> bool:
    """Whether the end of an unterminated call is inside a parameter value."""
    if body.count(_GEMMA_Q) % 2:
        return True
    closed_block = max(body.rfind(c) for c in _BLOCK_CLOSERS)
    for opener, closer in _VALUE_MARKERS:
        found = [m.start() for m in opener.finditer(body)]
        if not found:
            continue
        if opener.pattern.startswith("<parameter"):
            tail = body[found[-1] :].rstrip()
            if re.search(
                r"\n</(?:parameter|function)>$|</parameter>(?:\n\s*|\s*\n)</function>",
                tail,
            ):
                continue
        elif found[-1] < max(body.rfind(closer), closed_block):
            continue
        # a garbled key (``<parameter=file_path": /x"}``, seen from Claude Code's models)
        # whose value shows its own closing quote is finished
        tail = body[found[-1] :]
        if not (
            re.match(r'<parameter=[\w.\-]+"', tail)
            and tail.rstrip().endswith(('"}', '"'))
        ):
            return True
    return False


def _json_units(text: str) -> list[str]:
    """Prefixes of ``text`` that end at a complete JSON value (no repair), longest first."""
    decoder = json.JSONDecoder()
    for marker in ("[ARGS]", "<|message|>"):
        at = text.find(marker)
        if at >= 0:
            start = at + len(marker)
            start += len(text[start:]) - len(text[start:].lstrip())
            try:
                _, end = decoder.raw_decode(text, start)
            except (ValueError, RecursionError):
                return []
            return [text[:end]]
    listed = text.startswith("[")
    if not (listed or text.startswith("{")):
        return []
    out: list[str] = []
    i = 1 if listed else 0
    while True:
        while i < len(text) and text[i] in " \n\t\r,;":
            i += 1
        if i >= len(text) or text[i] != "{":
            break
        try:
            _, i = decoder.raw_decode(text, i)
        except (ValueError, RecursionError):
            break
        out.append(text[:i] + ("]" if listed else ""))
    return out[::-1]


def _complete_calls(body: str, fmt: ToolFormat, tools: Any) -> list[Call]:
    """The calls of an unterminated body that were already complete. The open one is never
    repaired into a call."""
    return _complete_unit(body, fmt, tools)[0]


def _complete_unit(body: str, fmt: ToolFormat, tools: Any) -> tuple[list[Call], str]:
    """``_complete_calls``, and the text behind the last of them."""
    text = body.strip().removeprefix("<|python_tag|>").strip()
    candidates = _json_units(text)
    ends: set[int] = set()
    closers: tuple[str, ...] = _UNIT_CLOSERS
    if fmt.parse is _families.pythonic:
        closers = (")",)
    for closer in closers:
        ends.update(m.end() for m in re.finditer(re.escape(closer), text))
    for end in sorted(ends, reverse=True):
        head = text[:end]
        rest = text[end:].strip()
        if head.endswith("</function>"):
            if rest and not rest.startswith("<function="):
                continue
            # a Qwen call that ran to its end, not closing markers quoted in a value
            if "<parameter=" in head and not _FUNCTION_DONE.search(head):
                continue
        if any(len(o.findall(head)) != head.count(c) for o, c in _VALUE_MARKERS):
            continue  # the closer is text inside a value that is still open
        if closers == (")",) and head.startswith("["):
            head += "]"
        candidates.append(head)
    grammar = fmt.span.values
    if grammar and grammar.call_close and grammar.call_close in text:
        rest = text[text.index(grammar.call_close) + len(grammar.call_close) :]
        if not _only_a_next_call(rest, (grammar.call_start,)):
            return (
                [],
                text,
            )  # text follows the closer: it may have been a line of the value
    for candidate in candidates:
        if (
            grammar
            and grammar.newline_closers
            and grammar.call_close
            and candidate.endswith(grammar.call_close)
        ):
            # a cut: only a call written to its end, not closing markers quoted in a value
            if re.search(grammar.open, candidate) and not re.search(
                rf"{re.escape(grammar.close)}[ \t]*\n\s*{re.escape(grammar.call_close)}$",
                candidate,
            ):
                continue
        try:
            calls = _read_call(fmt, candidate, tools)
        except Exception:  # noqa: BLE001 - not a complete unit
            continue
        # (a list's candidate carries the bracket that closes it, which the text does not)
        end = len(candidate) - (not text.startswith(candidate))
        return calls, text[end:]
    return [], text


def _arguments_unwritten(tail: str) -> bool:
    """Whether a body the model ended by itself, without its end marker, stops before the call's arguments are
    written out: JSON arguments that do not decode, or an XML function with no closed parameter and no closer.
    Such a call is not sent: what it would run with is not what the model meant to write."""
    text = tail.strip().removeprefix("<|python_tag|>").strip()
    for marker in ("[ARGS]", "<|message|>"):
        if marker in text:
            return not _decodes(text.split(marker, 1)[1])
    if text.startswith(("{", "[")):
        if _decodes(text):
            return False
        found = _SPLIT_ARGS.search(text)
        return found is None or not _decodes(text[found.end() :])
    if text.startswith("<function="):
        return "</parameter>" not in text and "</function>" not in text
    return False


def _decodes(text: str) -> bool:
    """Whether ``text`` starts with one complete JSON object or array."""
    text = text.lstrip()
    if not text.startswith(("{", "[")):
        return False
    try:
        json.JSONDecoder().raw_decode(text)
    except (ValueError, RecursionError):
        return False
    return True


def _cut_call_text(body: str, tools: Any) -> bool:
    """Whether an unfinished body is tool markup (else prose that merely mentions a marker)."""
    head = body.strip()
    return (
        not head
        or head.startswith(("<", "{", "[", "call:", "name=", "to="))
        or any(m in head for m in ("[ARGS]", "<arg_key>", "<|message|>"))
        or head.startswith(tuple(_known_tools(tools)) or ("\0",))
        # a cut inside the tool's name
        or any(name.startswith(head) for name in _known_tools(tools))
    )


def cut_whole_message(text: str, tools: Any) -> bool:
    """Whether a cut message with no start marker is an unfinished call to a declared tool."""
    head = text.strip().removeprefix("<|python_tag|>").strip()
    names = "|".join(re.escape(n) for n in _known_tools(tools))
    if not names:
        return False
    return bool(
        re.match(rf'\[?\s*\{{\s*"(?:name|function)"\s*:\s*"(?:{names})"', head)
        or re.match(rf"\[?\s*(?:{names})\(", head)
        or re.match(rf"(?:<\|channel\|>\w*\s*)?to=(?:functions\.)?(?:{names})\b", head)
    )


def _only_a_next_call(rest: str, starts) -> bool:
    """Whether what follows the end of a call is nothing, or (the beginning of) the next call."""
    rest = rest.strip()
    return not rest or any(
        s and (rest.startswith(s) or s.startswith(rest)) for s in starts
    )


def stray_close(rest: str, grammar: ValueGrammar, formats) -> bool:
    """Whether the text after a block still closes a value: the block's end marker was text
    inside that value, so the call read from it was shortened."""
    at = rest.find(grammar.close)
    if at < 0:
        return False
    following = next_start(rest, formats)
    return following is None or following[0] > at


def parse_block(
    text: str,
    marker_at: int,
    group: Sequence[ToolFormat],
    tools: Any,
    final: bool,
    memo: dict | None = None,
    *,
    cut: bool = False,
    lost: list | None = None,
    recover: bool = False,
) -> tuple[list[Call], int, bool] | None:
    """Parse the call whose start marker sits at ``marker_at``.

    Returns ``(calls, end, dropped)``: the calls and the index just past the
    call. ``([], end, True)`` means a complete span that looks like a call but
    parses in no format: it is dropped, never shown (tool markup does not
    reach the content stream). ``([], end, False)`` means the marker was not a
    call at all (prose that mentions it): only the marker is skipped and the
    text stays visible. None means the span is still open (and not ``final``).
    At end of output an unterminated span is parsed to the end when the model
    ended there itself and no parameter value is open. Otherwise (``cut``, or an
    open value) only the calls already complete inside it are returned, and the
    open call is dropped (``lost`` gets an entry).
    """
    open_span = False
    truncated = False
    rejected_end: int | None = None
    unfinished: str | None = None
    unreadable: tuple[str, int] | None = None
    for fmt in group:
        body_start = marker_at + len(fmt.start)
        span = _span_end(text, fmt, body_start, memo)
        if span is None and final and not cut:
            end = text.rstrip()
            if (
                fmt.end == "</tool_call>"
                # on its own line or right after a closer, with a value before it
                and re.search(r"(?:\n|</parameter>|</function>)</tool_call>$", end)
                and not re.search(r"<parameter=[^>\n]*>\s*</tool_call>$", end)
                and text[body_start:].lstrip().startswith("<function=")
            ):
                span = (len(end) - len(fmt.end), len(end))
        if span is None:
            if not final:
                open_span = True
                continue
            if fmt.close_required:
                # Cut off before its end marker (max_tokens): truncated markup, never a call.
                truncated = True
                continue
            tail = text[body_start:]
            # (raw values: an end that never came cannot be told from a closer quoted in a value)
            if (
                cut
                or fmt.span.values
                or _open_value(tail)
                or _arguments_unwritten(tail)
            ):
                done = _only_declared(_complete_calls(tail, fmt, tools), tools)
                if done:
                    if lost is not None:
                        lost.append(fmt.name)
                    return done, len(text), True
                unfinished = tail
                continue
            span = (len(text), len(text))
        body = text[body_start : span[0]]
        try:
            calls = _read_call(fmt, body, tools)
        except AmbiguousCallError:
            logger.warning("rejected %s tool call (%d chars)", fmt.name, len(body))
            if lost is not None:
                lost.append(AMBIGUOUS)
            truncated = True
            rejected_end = span[1]
            continue
        except Exception:  # noqa: BLE001 - any parser failure = not this format
            logger.debug("rejected %s tool call (%d chars)", fmt.name, len(body))
            if span == (len(text), len(text)):
                # the reply ended inside the block, behind a whole call: the calls that are written to their own end
                done = _only_declared(_complete_calls(body, fmt, tools), tools)
                if done:
                    if lost is not None:
                        lost.append(fmt.name)
                    return done, len(text), True
            if unreadable is None:
                unreadable = (body, span[1])
            continue
        declared_calls = _only_declared(calls, tools)
        if (
            lost is not None
            and span == (len(text), len(text))
            and fmt.span.member
            and fmt.span.member[1] in body
            and body.rsplit(fmt.span.member[1], 1)[1].strip()
        ):
            lost.append(
                fmt.name
            )  # a reader that passes over an unfinished member says so
        if calls and not declared_calls:
            if lost is not None:
                lost.append(UNDECLARED)
            return [], span[1], True  # markup of an undeclared tool: dropped
        return declared_calls, span[1], False
    if open_span:
        return None
    if truncated or (unfinished is not None and _cut_call_text(unfinished, tools)):
        logger.warning("dropped a tool call cut off before its end")
        if lost is not None:
            lost.append(group[0].name)
        return (
            [],
            rejected_end if recover and rejected_end is not None else len(text),
            True,
        )
    if unreadable is not None and (
        _CALL_LOOK.match(unreadable[0]) or _cut_call_text(unreadable[0], tools)
    ):
        logger.warning(
            "rejected %s tool call (%d chars)",
            group[0].name,
            len(unreadable[0]),
        )
        if lost is not None:
            lost.append(group[0].name)
        return [], unreadable[1], True
    # Not a call (prose): skip past the marker, keeping the text visible.
    return [], marker_at + len(group[0].start), False


def _outer_members(body: str, *, pythonic: bool) -> list[tuple[int, int]]:
    """Lexically separate balanced top-level values, never values inside strings.

    A damaged member may be invalid JSON/Python but must still balance: guessing
    through an open string or bracket could turn argument data into another call.
    """
    start, stop = 0, len(body)
    if body.startswith("[") and body.endswith("]"):
        start, stop = 1, stop - 1
    spans = []
    stack: list[str] = []
    quote = ""
    at = first = start
    while at < stop:
        char = body[at]
        if quote:
            if char == "\\":
                at += 2
                continue
            if body.startswith(quote, at):
                at += len(quote)
                quote = ""
                continue
        elif char == '"' or pythonic and char == "'":
            quote = char
            if pythonic and body.startswith(char * 3, at):
                quote *= 3
            at += len(quote)
            continue
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or "([{"[")]}".index(char)] != stack.pop():
                return []
            if not stack:
                spans.append((first, at + 1))
                first = at + 1
        elif not stack and char in ",; \t\r\n":
            if first == at:
                first += 1
        at += 1
    return spans


def recover_block_members(
    text: str, fmt: ToolFormat, tools: Any, *, include_rejected: bool = False
) -> list[tuple[str, list[Call]]]:
    """Read independent members of a rejected envelope, preserving rejected text.

    Boundaries come only from top-level syntax or unquoted native markers.
    Never resynchronize through unbalanced arguments or guess a missing wrapper.
    """
    raw = text[len(fmt.start) :].removesuffix(fmt.end)
    body = raw.strip()
    leading, trailing = raw[: len(raw) - len(raw.lstrip())], raw[len(raw.rstrip()) :]
    if fmt.whole:
        body = body.removeprefix("<|python_tag|>").lstrip()
    grammar = fmt.span.values
    spans: list[tuple[int, int, str]] = []
    markers: tuple[str, ...]
    if body.startswith("<function="):
        markers = ("<function=", "</function>")
        declared = {
            p
            for t in openai_tools(tools) or []
            for p in (t["function"].get("parameters") or {}).get("properties", {})
        }
        at = 0
        while found := _PARAM_OPEN.search(body, at):
            end = _value_end(body, found.end(), declared - {found[1].strip()})
            if end is None:
                return []
            spans.append((found.end(), end, found[0]))
            at = end + len("</parameter>")
    elif grammar and grammar.call_start and grammar.call_close:
        markers = (grammar.call_start, grammar.call_close)
        try:
            spans = _quoted_values(body, grammar, check_duplicates=False)
        except AmbiguousCallError:
            return []
    else:
        markers = fmt.span.member

    bounds: list[tuple[int, int]] = []
    if markers:
        protected = iter(spans)
        span = next(protected, None)
        start = None
        scan_at, quote = 0, ""
        pattern = re.compile(re.escape(markers[0]) + "|" + re.escape(markers[1]))
        for match in pattern.finditer(body):
            while span is not None and span[1] <= match.start():
                span = next(protected, None)
            if span is not None and span[0] <= match.start():
                continue
            if fmt.span.quote:
                scan_at, quote = _scan_string(
                    body,
                    scan_at,
                    quote,
                    match.start(),
                    pythonic=fmt.span.quote == "pythonic",
                )
                if quote:
                    continue
            if match[0] == markers[0] and start is None:
                start = match.start()
            elif match[0] == markers[1] and start is not None:
                bounds.append((start, match.end()))
                start = None
    else:
        bounds = _outer_members(body, pythonic=fmt.parse is _families.pythonic)
        if len(bounds) < 2:
            return []
        # Array brackets frame the shared envelope, rather than a member.
        if body.startswith("[") and body.endswith("]"):
            body = body[1:-1]
            bounds = [(start - 1, end - 1) for start, end in bounds]

    members: list[tuple[str, list[Call]]] = []
    copied = 0
    for start, end in bounds:
        if copied < start:
            members.append((body[copied:start], []))
        wire = body[start:end]
        try:
            calls = _only_declared(_read_call(fmt, wire, tools), tools)
        except Exception:  # noqa: BLE001 - rejected member stays text
            calls = []
        members.append((wire, calls))
        copied = end
    if copied < len(body):
        members.append((body[copied:], []))
    if not any(calls for _, calls in members) and not include_rejected:
        return []
    return [(leading, []), *members, (trailing, [])]


#: set while the server runs its own web tool for a request: that tool's name and how it is told to open a page
own_web_tool: ContextVar[tuple[str, dict] | None] = ContextVar(
    "own_web_tool", default=None
)
_OPENS = re.compile(
    r"(?:^|[_.-])(?:open|fetch|visit|browse|read|get|load|view)(?:$|[_.-])"
)


def _as_own_web_call(call: Call, declared: Any) -> Call | None:
    """A page the model asks for under a name nobody declared (``web_open_url``), as a call of the server's own web tool.

    Models trained on other tool sets write such names after a search; dropped, the call became the answer the person
    read. Only a call that carries one web address and nothing else, and only where the server runs the tool itself."""
    own = own_web_tool.get()
    if own is None or own[0] not in declared or not _OPENS.search(call["name"].lower()):
        return None
    try:
        args = json.loads(call["arguments"])
    except ValueError:
        return None
    if not isinstance(args, dict) or len(args) != 1:
        return None
    (url,) = args.values()
    if not isinstance(url, str) or not re.match(r"https?://\S+$", url.strip()):
        return None
    made = json.dumps({**own[1], "url": url.strip()}, ensure_ascii=False)
    return {**call, "name": own[0], "arguments": made}


def _only_declared(calls: list[Call], tools: Any) -> list[Call]:
    """Drop calls to tools the request did not declare (a client cannot run them);
    with no declared tools nothing is filtered.

    A model-emitted name whose ``.`` / ``/`` separators do not match a declared name
    verbatim is mapped to the single declared tool whose canonical (``.`` and ``/`` →
    ``_``) form matches it (rapid-mlx 2b936976): exact names win, ambiguous or unknown
    names are still dropped."""
    declared = _known_tools(openai_tools(tools))
    if not declared:
        return calls

    def canonical(name: str) -> str:
        return name.replace(".", "_").replace("/", "_")

    kept: list[Call] = []
    dropped: set[str] = set()
    mapped: list[tuple[str, str]] = []
    for c in calls:
        name = c["name"]
        if name in declared:
            kept.append(c)
            continue
        candidates = [d for d in declared if canonical(d) == canonical(name)]
        if len(candidates) == 1:
            mapped.append((name, candidates[0]))
            kept.append({**c, "name": candidates[0]})
        elif (page := _as_own_web_call(c, declared)) is not None:
            mapped.append((name, page["name"]))
            kept.append(page)
        else:
            dropped.add(name)
    if mapped:
        logger.warning(
            "mapped %d model-emitted tool name(s) to declared tools", len(mapped)
        )
    if dropped:
        logger.warning("dropped calls to %d undeclared tool(s)", len(dropped))
    return kept


def whole_calls(
    text: str,
    formats: Sequence[ToolFormat],
    tools: Any,
    *,
    cut: bool = False,
    lost: list | None = None,
):
    """The calls of a message that is nothing but calls (``whole`` formats), or None. The complete ones of a message that
    stopped short (``cut``), or that the model itself ended inside a further call; what follows them is noted in ``lost``.
    A message that goes on with anything else is an answer, and none of it is a call."""
    for fmt in formats:
        if fmt.whole:
            try:
                calls = fmt.parse(text, tools)
                # with no marker around it, JSON that names no declared tool is what the model answered
                if calls and not _only_declared(calls, openai_tools(tools)):
                    continue
                return calls
            except Exception:  # noqa: BLE001
                done, rest = _complete_unit(text, fmt, tools)
                if not done:
                    continue
                rest = rest.lstrip(" \n\r\t,;]")
                if cut or (
                    _only_declared(done, tools) == done and _starts_a_call(rest, tools)
                ):
                    if rest and lost is not None:
                        lost.append("whole")
                    return done
    return None


def _stops_short(text: str) -> bool:
    """Whether ``text`` is JSON that ends before it is written out; damage before the end is something else."""
    try:
        json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as e:
        return e.pos >= len(text.rstrip()) or e.msg.startswith("Unterminated string")
    except (ValueError, RecursionError):
        return False
    return False


def _starts_a_call(rest: str, tools: Any) -> bool:
    """Whether ``rest``, behind a whole call, is the beginning of another one that was not written out: nothing, an
    unfinished JSON object, or a declared tool's name (or its start) with an argument list still open."""
    if not rest:
        return True
    if rest.startswith("{"):
        return _stops_short(rest)
    name, opened, arguments = rest.partition("(")
    known = _known_tools(openai_tools(tools))
    if not opened:
        return any(n.startswith(name) for n in known)
    return name in known and not arguments.rstrip(" \n]").endswith(")")


def _tidy(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def record_tool_outcome(parsed: int, markup_failed: int) -> None:
    """Add one parse outcome to the current request's record (counts only, never text): calls parsed,
    and tool-call markup blocks that yielded no call. Read back through the finished-request ring."""
    try:
        from .request_tracker import current_request_info

        info: Any = current_request_info.get()
        if info is None:
            return
        info.tool_calls_parsed = (
            getattr(info, "tool_calls_parsed", None) or 0
        ) + parsed
        info.tool_markup_failed = (
            getattr(info, "tool_markup_failed", None) or 0
        ) + markup_failed
    except Exception:  # noqa: BLE001 - telemetry must never break a response
        pass


def parse_tool_output(
    text: str,
    formats: Sequence[ToolFormat],
    tools: Any = None,
    *,
    record: bool = True,
    cut: bool = False,
    lost: list | None = None,
) -> tuple[list[Call], str]:
    """Extract tool calls from a finished model output (and record the outcome on the request).

    Returns ``(calls, remaining_text)``: calls in output order, arguments typed
    with ``tools``' schemas; the text with every parsed call span removed.
    ``cut``: the output stopped short (:func:`output_was_cut`), so an open call
    is dropped, never repaired.
    """
    if not text:
        return [], text or ""
    tools = openai_tools(tools)
    left: list = []
    whole = whole_calls(text, formats, tools, cut=cut, lost=left)
    if whole:
        whole = _only_declared(whole, tools)
    if whole:
        out = coerce_tool_calls(whole, tools) or []
        if record:
            record_tool_outcome(len(out), len(left))
        if lost is not None:
            lost.extend(left)
        return out, ""
    if cut and any(f.whole for f in formats) and cut_whole_message(text, tools):
        if record:
            record_tool_outcome(0, 1)
        if lost is not None:
            lost.append("whole")
        return [], ""
    failed = 0
    calls: list[Call] = []
    kept: list[str] = []
    pos = 0
    any_dropped = False
    while True:
        found = next_start(text, formats, pos)
        if found is None:
            break
        at, _marker, group = found
        got, end, dropped = parse_block(
            text, at, group, tools, final=True, cut=cut, lost=lost
        )
        grammar = group[0].span.values
        if (
            got
            and grammar
            and cut
            and not _only_a_next_call(text[end:], [f.start for f in formats])
        ):
            # cut by a limit with text after the call: its end may be a line of the value
            logger.warning("dropped a call whose end is not certain in a cut reply")
            if lost is not None:
                lost.append(AMBIGUOUS)
            got, dropped, end = [], True, len(text)
        if got and grammar and stray_close(text[end:], grammar, formats):
            logger.warning(
                "dropped a call whose value holds the whole closing sequence"
            )
            if lost is not None:
                lost.append(group[0].name)
            got, dropped, end = [], True, len(text)
        if got:
            kept.append(text[pos:at])
            calls.extend(got)
        elif dropped:
            kept.append(text[pos:at])
            any_dropped = True
        else:
            kept.append(text[pos:end])
        if not got:
            failed += 1
        pos = end
    kept.append(text[pos:])
    if not calls:
        if record:
            record_tool_outcome(0, failed)
        return [], _tidy("".join(kept)) if any_dropped else text
    out = coerce_tool_calls(calls, tools) or []
    if record:
        record_tool_outcome(len(out), failed)
    return out, _tidy("".join(kept))
