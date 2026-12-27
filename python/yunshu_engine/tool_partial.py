"""What of an unfinished tool call can already be sent: its name, and the start of its arguments.

While a call is open the streamer asks :func:`partial_arguments` for the longest prefix of the call's
final arguments JSON that can no longer change. Only declared string arguments stream: numbers,
objects and undeclared values wait for the whole call. The finished call is parsed as always; the
streamer sends what is left of its arguments only if they start with what was already sent, so a
wrong prefix never replaces bytes already sent. Gateway recovery keeps an opened call on its
original index, retaining raw JSON and repeated tagged members as vLLM does.

A format that has no entry here sends its calls whole (``WHOLE`` names them and why)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from .tool_arguments import coerce_tool_arguments


@dataclass(frozen=True)
class _Tags:
    """A format that writes each argument between tags."""

    name: str  # regex: group 1 is the function name
    param: str  # regex: group 1 is the argument name; the value starts where it ends
    close: str
    # "newline": the reader strips the newlines the template puts around a value; None: whether
    # a reader keeps white space at the start of a value varies, so such a value waits
    trim: str | None = None
    # the reader decodes a value that looks like JSON, so such a value waits
    decodes: bool = False
    tail: str = ""


_QWEN = _Tags(
    r"^\s*<function=([^>\n]+)>",
    r"<parameter=([^>\n]+)>",
    "</parameter>",
    trim="newline",
    tail="</function>",
)
_ATEM = _Tags(
    r'<atem:invoke\b[^>]*?\bname="([^"]+)">',
    r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>\n]*>',
    "</atem:parameter>",
    decodes=True,
    tail="</atem:invoke>",
)
_DSML = _Tags(
    r'^\s*<｜DSML｜invoke name="([^"]+)">',
    r'<｜DSML｜parameter name="([^"]+)" string="true">',
    "</｜DSML｜parameter>",
    tail="</｜DSML｜invoke>",
)
_GLM = _Tags(
    r"^\s*([\w.\-]+)(?=\s*<arg_key>)",
    r"<arg_key>([^<]*)</arg_key>\s*<arg_value>",
    "</arg_value>",
)

TAG_FORMATS: dict[str, _Tags] = {
    "qwen3_coder": _QWEN,
    "minimax_m2": _Tags(
        r'<invoke name="?([^">]+)"?>',
        r'<parameter name="?([^">]+)"?>',
        "</parameter>",
        tail="</invoke>",
    ),
    "atem": _ATEM,
    "muse_spark": _ATEM,
    "deepseek_v32": _DSML,
    "deepseek_v4": _DSML,
    "glm47": _GLM,
    "laguna": _GLM,
    "longcat": _Tags(
        r"^\s*([\w.\-]+)(?=\s*<longcat_arg_key>)",
        r"<longcat_arg_key>([^<]*)</longcat_arg_key>(?:\\n|\s)*<longcat_arg_value>",
        "</longcat_arg_value>",
    ),
    "gemma4": _Tags(r"^\s*call:([\w.\-]+)\{", r'([\w\-]+):<\|"\|>', '<|"|>'),
    "function_gemma": _Tags(r"^\s*call:(\w+)\{", r"(\w+):<escape>", "<escape>"),
    "kimi_k3": _Tags(
        r'<\|open\|>call tool="([^"]+)"[^<]*<\|sep\|>',
        r'<\|open\|>argument key="([^"]+)"[^<]*<\|sep\|>',
        "<|close|>argument<|sep|>",
        tail="<|close|>call<|sep|>",
    ),
}

# formats whose arguments are JSON text the model writes itself, after a header
RAW_JSON_FORMATS = {
    "kimi_k2": r"<\|tool_call_begin\|>(?:functions\.)?([\w.\-]+?)(?::\d+)?\s*"
    r"<\|tool_call_argument_begin\|>",
    "harmony": r"to=(?:functions\.)?([\w.\-]+)[^{]*?<\|message\|>",
    "mistral": r"^\s*([\w.\-]+)\[ARGS\]",
}

# formats that send a call only when it is whole, and why
WHOLE = {
    "llama3_json": "the message itself is the call: nothing says it is one until it ends",
    "json_message": "the message itself is the call: nothing says it is one until it ends",
    "llama3_pythonic": "Python literals: a value is not JSON until it is evaluated",
    "pythonic": "Python literals: a value is not JSON until it is evaluated",
    "harmony_suffix": "no start marker: the message is the call",
    "deepseek": "arguments inside a Markdown fence, read only when it closes",
    "minicpm5": "XML entities: the text of a value changes when the element is parsed",
    "phi4_mini": "a JSON list read as one value",
    "cohere2_moe": "a JSON list read as one value",
    "ergo": "no parser for its arguments before the block ends",
    "inkling": "the message kind is known only from its header and body together",
    "minimax_m3": "namespaced elements: values are typed and nested by the parser",
    "response_template": "the arguments sit under keys the template chooses",
    "template_probe": "the arguments sit under keys the template chooses",
    "template_probe_json": "the arguments sit under keys the template chooses",
}

_DECODABLE = tuple('"{[-0123456789tfn')


def _hold_partial(text: str, markers: tuple[str, ...]) -> str:
    """``text`` up to the first marker, and less a tail that could still become one."""
    cut = len(text)
    for marker in markers:
        at = text.find(marker)
        if at >= 0:
            cut = min(cut, at)
    text = text[:cut]
    hold = 0
    for marker in markers:
        for n in range(min(len(marker) - 1, len(text)), hold, -1):
            if text.endswith(marker[:n]):
                hold = n
                break
    return text[: len(text) - hold]


def _unclosed(text: str) -> str:
    """``text`` of a JSON object without the brace that closes it: only a whole call closes."""
    if not text.endswith(("}", "]")):
        return text  # the common case: nothing at the end that could close it
    depth, quoted, escaped = 0, False, False
    for i, ch in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth <= 0:
                return text[:i].rstrip()
    return text


def _json(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


class _Arguments:
    """The arguments object written so far."""

    def __init__(self, types: Mapping[str, object]) -> None:
        self.types = types
        self.text = "{"
        self.keys: set[str] = set()

    def takes(self, key: str) -> bool:
        return self.types.get(key) == "string" and key not in self.keys

    def add(self, key: str, value: str, *, complete: bool) -> None:
        sep = ", " if self.keys else ""
        self.keys.add(key)
        written = _json(value)
        self.text += f"{sep}{_json(key)}: {written if complete else written[:-1]}"


def _tag_arguments(spec: _Tags, body: str, types_of) -> tuple[str, str] | None:
    leading = len(body) - len(body.lstrip())
    head = re.match(spec.name, body.lstrip())
    if not head:
        return None
    name = head[1].strip()
    out = _Arguments(types_of(name))
    param = re.compile(r"\s*,?\s*" + spec.param)
    at = head.end() + leading
    # markers that may be the value's end, or the start of markup: nothing from them on is sent
    opener = re.match(r"<[\w:｜]+", spec.param)
    guards = (spec.close, *((opener[0],) if opener else ()))
    while found := param.match(body, at):
        key = found[1].strip()
        if not out.takes(key):
            break
        start = found.end()
        end = body.find(spec.close, start)
        # a closer is the value's end when the next argument follows it
        done = end >= 0 and bool(param.match(body, end + len(spec.close)))
        value = body[start:end] if done else body[start:]
        if not done:
            value = _hold_partial(value, guards)
        if spec.trim == "newline":
            if not value.startswith("\n"):
                break  # not the template's form: the whole call says what it is
            value = value[1:]
            if done:
                value = value.removesuffix("\n")
        elif value[:1].isspace():
            break
        # some readers turn a value of just "null" into null: it waits until it is longer
        word = value.strip().lower()
        if "null".startswith(word) or "none".startswith(word):
            break
        if spec.decodes and value.startswith(_DECODABLE):
            break
        # a reader may drop white space at the end of a value: it waits for the whole call
        ended = done and value == value.rstrip()
        value = value.rstrip()
        out.add(key, value, complete=ended)
        if not ended:
            break
        at = end + len(spec.close)
    return name, out.text


def _open_string(text: str) -> str | None:
    """The decodable part of a JSON string body (after its opening quote)."""
    cut = len(text)
    slash = text.rfind("\\")
    if slash >= 0:
        run = 0
        while slash - run >= 0 and text[slash - run] == "\\":
            run += 1
        if run % 2:  # an escape still being written
            cut = slash
        elif text[slash + 1 : slash + 2] == "u" and len(text) - slash < 6:
            cut = slash - 1
    u = text.rfind("\\u", 0, cut)
    if u >= 0 and cut - u < 6:
        cut = u
    try:
        value = cast(str, json.loads(f'"{text[:cut]}"'))
    except ValueError:
        return None
    # half a surrogate pair waits for its other half
    if value and "\ud800" <= value[-1] <= "\udbff":
        value = value[:-1]
    return value


def _json_arguments(body: str, types_of) -> tuple[str, str] | None:
    """``{"name": "f", "arguments": {...}}``, as far as it has been written."""
    decoder = json.JSONDecoder()
    space = re.compile(r"[\s,]*")

    def skip(i: int) -> int:
        return space.match(body, i).end()  # type: ignore[union-attr]

    def key_at(i: int) -> tuple[str, int] | None:
        if body[i : i + 1] != '"':
            return None
        try:
            key, i = decoder.raw_decode(body, i)
        except ValueError:
            return None
        i = skip(i)
        return (key, skip(i + 1)) if body[i : i + 1] == ":" else None

    at = skip(0)
    if body[at : at + 1] != "{":
        return None
    at, name = skip(at + 1), None
    while found := key_at(at):
        key, at = found
        if key == "name":
            try:
                name, at = decoder.raw_decode(body, at)
            except ValueError:
                return None
            if not isinstance(name, str):
                return None
            at = skip(at)
            continue
        if key not in ("arguments", "parameters") or name is None:
            return None
        if body[at : at + 1] != "{":
            return None
        out = _Arguments(types_of(name))
        at = skip(at + 1)
        while inner := key_at(at):
            arg, at = inner
            if not out.takes(arg) or body[at : at + 1] != '"':
                break
            try:
                value, at = decoder.raw_decode(body, at)
            except ValueError:
                open_value = _open_string(body[at + 1 :])
                if open_value is not None:
                    out.add(arg, open_value, complete=False)
                break
            out.add(arg, value, complete=True)
            at = skip(at)
        return name, out.text
    return None


def partial_arguments(
    fmt_name: str, body: str, types_of, *, verbatim: bool = False
) -> tuple[str, str] | None:
    """``(function name, stable prefix of its arguments JSON)`` of an open call body, or None when
    the name is not certain yet or the format sends calls whole.

    ``types_of(name)`` gives the declared type of each argument of the function."""
    head = body.lstrip()
    if fmt_name in ("hermes", "yunshu_json", "json_tools", "qwen3_coder", "glm47"):
        if head.startswith("<function="):
            return _tag_arguments(_QWEN, body, types_of)
        if head.startswith("{"):
            if not verbatim:
                return _json_arguments(body, types_of)
            seen = _json_call_wire(body, final=False)
            if seen:
                name, prefix = seen
                return name, _stable_json_strings(prefix, types_of(name))
            return None
    if spec := TAG_FORMATS.get(fmt_name):
        return _tag_arguments(spec, body, types_of)
    if header := RAW_JSON_FORMATS.get(fmt_name):
        found = re.search(header, body)
        if not found:
            return None
        text = body[found.end() :].lstrip()
        if not text.startswith("{"):
            return None  # a name with no arguments after it reads as a call of {}
        prefix = _unclosed(_hold_partial(text, ("<|", "[TOOL_CALLS]")).rstrip())
        return found[1], prefix
    return None


def _stable_json_strings(text: str, types: Mapping[str, object]) -> str:
    """Only declared literal string values are immune to later schema coercion.

    Keep their original JSON bytes, holding a nonstring parameter and everything
    after it just as the canonical JSON incremental reader does.
    """
    decoder = json.JSONDecoder()
    space = re.compile(r"\s*")
    at, stable = 1, 1
    try:
        while True:
            at = space.match(text, at).end()  # type: ignore[union-attr]
            key, at = decoder.raw_decode(text, at)
            if not isinstance(key, str) or types.get(key) != "string":
                break
            at = space.match(text, at).end()  # type: ignore[union-attr]
            if text[at : at + 1] != ":":
                break
            at = space.match(text, at + 1).end()  # type: ignore[union-attr]
            if text[at : at + 1] != '"':
                break
            try:
                _, at = decoder.raw_decode(text, at)
            except json.JSONDecodeError as exc:
                if exc.msg.startswith("Unterminated string"):
                    return text
                break
            stable = at
            at = space.match(text, at).end()  # type: ignore[union-attr]
            if text[at : at + 1] != ",":
                break
            at += 1
    except (ValueError, RecursionError):
        pass
    return text[:stable]


def _json_call_wire(body: str, *, final: bool) -> tuple[str, str] | None:
    """A complete JSON header followed by the model's actual argument bytes.

    As in vLLM Hermes, later malformed JSON remains in this same call. Never
    open from a regex match in a quoted string, a wrong separator or a scalar
    arguments value. Withhold the argument object's closer until completion.
    """
    decoder = json.JSONDecoder()
    space = re.compile(r"\s*")

    def skip(at: int) -> int:
        return space.match(body, at).end()  # type: ignore[union-attr]

    at = skip(0)
    if body[at : at + 1] != "{":
        return None
    at += 1
    name = None
    try:
        while True:
            at = skip(at)
            key, at = decoder.raw_decode(body, at)
            at = skip(at)
            if body[at : at + 1] != ":":
                return None
            at += 1
            at = skip(at)
            if key in ("arguments", "parameters"):
                if not name or body[at : at + 1] != "{":
                    return None
                raw = body[at:]
                if final:
                    try:
                        _, end = decoder.raw_decode(raw)
                    except (ValueError, RecursionError):
                        # Match vLLM's JSON stream: remove the outer call's
                        # brace, preserving malformed arguments without repair.
                        return name, raw.rstrip().removesuffix("}").rstrip()
                    return name, raw[:end]
                try:
                    _, end = decoder.raw_decode(raw)
                    return name, raw[: end - 1].rstrip()
                except json.JSONDecodeError as exc:
                    tail = raw[exc.pos :].strip()
                    if (
                        not exc.msg.startswith("Unterminated string")
                        and tail
                        and not any(
                            word.startswith(tail) for word in ("true", "false", "null")
                        )
                    ):
                        return None
                except RecursionError:
                    return None
                return name, raw
            if key != "name":
                return None
            name, at = decoder.raw_decode(body, at)
            if not isinstance(name, str) or not name:
                return None
            at = skip(at)
            if body[at : at + 1] != ",":
                return None
            at += 1
    except (ValueError, RecursionError):
        return None


def finished_arguments(fmt_name: str, body: str, types_of) -> tuple[str, str] | None:
    """Finish already opened arguments; never manufactures an empty replacement.

    JSON bytes pass through as vLLM streams them. For a repeated tagged string
    parameter, keep the repeated JSON member on that same call (last value wins
    when clients decode it). This does not relax whole-message parsing.
    """
    if body.lstrip().startswith("{"):
        return _json_call_wire(body, final=True)
    if header := RAW_JSON_FORMATS.get(fmt_name):
        found = re.search(header, body)
        if found:
            raw = body[found.end() :].removesuffix(
                "<|tool_call_end|>" if fmt_name == "kimi_k2" else ""
            )
            return _json_call_wire(
                '{"name":' + _json(found[1]) + ',"arguments":' + raw + "}",
                final=True,
            )
    spec = (
        _QWEN if body.lstrip().startswith("<function=") else TAG_FORMATS.get(fmt_name)
    )
    if spec is None:
        return None
    head = re.match(spec.name, body)
    if not head:
        return None
    name = head[1].strip()
    if spec.close in ('<|"|>', "<escape>"):
        raw = body[head.end() - 1 :].strip()
        if not raw.endswith("}"):
            return None
        pieces = []
        at = 0
        while True:
            opened = raw.find(spec.close, at)
            if opened < 0:
                pieces.append(raw[at:])
                break
            closed = raw.find(spec.close, opened + len(spec.close))
            if closed < 0:
                return None
            pieces.extend(
                (raw[at:opened], _json(raw[opened + len(spec.close) : closed]))
            )
            at = closed + len(spec.close)
        # JSON strings hide every colon/comma/brace they contain. Only native
        # object keys need translation, including the last key with no value.
        key_pattern = re.compile(r'"(?:\\.|[^"\\])*"|([{,]\s*)(\w+)\s*:\s*')
        wire = key_pattern.sub(
            lambda m: (
                m[0]
                if m[1] is None
                else m[1].strip()
                + (" " if m[1].strip() == "," else "")
                + _json(m[2])
                + ": "
            ),
            "".join(pieces),
        )
        return name, wire
    at = head.end()
    pattern = spec.param.replace('string="true"', 'string="(?:true|false)"')
    param = re.compile(r"\s*,?\s*" + pattern)
    parts = []
    while found := param.match(body, at):
        key = found[1].strip()
        end = body.find(spec.close, found.end())
        if end < 0:
            return None
        value = body[found.end() : end]
        if spec.trim == "newline":
            value = value.removeprefix("\n").removesuffix("\n")
        elif value != value.strip():
            return None
        typed: object = value
        if 'string="false"' in found[0] or spec.decodes:
            try:
                typed = json.loads(value)
            except (ValueError, RecursionError):
                if 'string="false"' in found[0]:
                    return None
        types = types_of(name)
        converted = coerce_tool_arguments(
            name,
            json.dumps({key: typed}, ensure_ascii=False),
            {name: {"type": "object", "properties": {key: {"type": types.get(key)}}}},
            raw_text_values=True,
        )
        parts.append(converted[1:-1])
        at = end + len(spec.close)
    if not parts or body[at:].strip() != spec.tail:
        return None
    return name, "{" + ", ".join(parts) + "}"
