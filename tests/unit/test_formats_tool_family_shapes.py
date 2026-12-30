"""The family table moved to arch/formats/tool_family_shapes.py: the grammar built from it equals the old code.

``_old_build_native_grammar`` is a frozen copy of ``build_native_grammar`` from git (b279aea0c, before the move) and is
the oracle. Every family key is crossed with ten base formats (their start/end markers), two tokenizers (plain and
with special tokens), parallel on and off, and four forced choices (any, two names, a missing name). The output or the
raised error (type and message) must match exactly.
"""

from __future__ import annotations

import itertools
import json
import re
from types import SimpleNamespace
from typing import Any

import pytest

from yunshu_engine import tool_family_grammar as tfg
from yunshu_engine.arch import formats
from yunshu_engine.tool_call_grammar import ToolSpec
from yunshu_engine.tool_format import (
    DEEPSEEK,
    DSML,
    DSML_V4,
    GLM,
    HARMONY,
    HERMES,
    KIMI,
    LLAMA_JSON,
    MISTRAL,
    PYTHONIC,
)

FAMILIES = [
    "hermes",
    "yunshu_json",
    "llama3_json",
    "harmony",
    "mistral",
    "kimi_k2",
    "deepseek",
    "glm47",
    "deepseek_v32",
    "deepseek_v4",
    "llama3_pythonic",
    "pythonic",
    "nope",
]
BASES = [
    HERMES,
    DEEPSEEK,
    DSML,
    DSML_V4,
    GLM,
    PYTHONIC,
    MISTRAL,
    KIMI,
    HARMONY,
    LLAMA_JSON,
]
SPECIAL = {
    "<|python_tag|>",
    "<tool_call>",
    "</tool_call>",
    "<|channel|>",
    "<|message|>",
    "<|call|>",
    "<|start|>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
    "<|tool_calls_section_end|>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁sep｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁calls▁end｜>",
    "[TOOL_CALLS]",
    "<｜DSML｜invoke",
    "</｜DSML｜invoke>",
}


class _SpecialTokenizer:
    def __init__(self) -> None:
        self._ids = {t: 1000 + i for i, t in enumerate(sorted(SPECIAL))}
        self.all_special_tokens = sorted(SPECIAL)[:4]

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._ids.get(token)


PLAIN = SimpleNamespace(convert_tokens_to_ids=lambda _: None)
TOKENIZERS = [PLAIN, _SpecialTokenizer()]
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city", "days"],
    "additionalProperties": False,
}
OPT = {
    "type": "object",
    "properties": {
        "unit": {"enum": ["c", "f"]},
        "flag": {"type": "boolean"},
        "note": {"type": "string", "maxLength": 8, "pattern": "^[a-z ]+$"},
        "nothing": {"type": "null"},
        "count": {"type": "integer"},
    },
    "required": ["unit"],
}
SPECS = [ToolSpec("weather", SCHEMA), ToolSpec("opt", OPT)]
CHOICES = [None, "weather", "opt", "missing"]


def _outcome(fn: Any, *args: Any, **kwargs: Any) -> tuple:
    try:
        return ("ok", fn(*args, **kwargs))
    except Exception as exc:  # the oracle compares the error type and message too
        return ("err", type(exc).__name__, str(exc))


def _fmt(family: str, base: Any) -> SimpleNamespace:
    return SimpleNamespace(name=family, start=base.start, end=base.end)


def _mismatches(family: str, base: Any) -> list[tuple]:
    out = []
    for tok, parallel, only in itertools.product(TOKENIZERS, (True, False), CHOICES):
        kwargs = {"only": only, "parallel": parallel}
        fmt = _fmt(family, base)
        new = _outcome(tfg.build_native_grammar, SPECS, fmt, tok, **kwargs)
        old = _outcome(_old_build_native_grammar, SPECS, fmt, tok, **kwargs)
        if new != old:
            out.append((tok is PLAIN, parallel, only))
    return out


def test_table_keys_are_every_family_the_parsers_name():
    assert set(formats.table("tool_family_shapes")) == (set(FAMILIES) - {"nope"}) | {
        "gemma4",
        "minicpm5",
    }


@pytest.mark.parametrize("base", BASES, ids=lambda b: b.name)
@pytest.mark.parametrize("family", FAMILIES)
def test_grammar_equals_the_frozen_oracle(family, base):
    assert _mismatches(family, base) == []


@pytest.mark.parametrize(
    "family,key,value",
    [
        ("glm47", "args", "dsml"),
        ("deepseek", "start", "bracket"),
        ("mistral", "call", "tagged_json"),
        ("llama3_json", "start", "call"),
        ("pythonic", "args", "xml"),
        ("hermes", "start", "sum"),
    ],
)
def test_a_mutated_row_is_caught_by_the_oracle(monkeypatch, family, key, value):
    table = formats.table("tool_family_shapes")
    monkeypatch.setitem(table, family, {**table[family], key: value})
    assert any(_mismatches(family, base) for base in BASES)


# Frozen oracle: the build_native_grammar of git b279aea0c, verbatim except the package-absolute imports.
def _old_build_native_grammar(
    specs: Any, fmt: Any, tokenizer: Any, *, only: str | None, parallel: bool
) -> str:
    from yunshu_engine.tool_call_grammar import _q, _schema_type, _token_id

    hf = getattr(tokenizer, "_tokenizer", tokenizer)
    specials = set(getattr(hf, "all_special_tokens", []))
    get_added = getattr(hf, "get_added_vocab", None)
    if get_added is not None:
        specials.update(get_added())

    def lit(text: str) -> str:
        tid = _token_id(tokenizer, text)
        if tid is not None:
            return f"<[{tid}]>"
        # Envelopes can combine special tokens and ordinary header text.
        known = sorted((t for t in specials if t in text), key=len, reverse=True)
        if not known:
            return _q(text)
        pieces = re.split("(" + "|".join(re.escape(t) for t in known) + ")", text)
        return " ".join(
            f"<[{_token_id(tokenizer, p)}]>" if p in specials else _q(p)
            for p in pieces
            if p
        )

    def js(schema: dict) -> str:
        return "%json " + json.dumps(schema, ensure_ascii=False)

    text_rules: list[str] = []

    def value(schema: dict, close: str, *, python: bool = False) -> str:
        kind = _schema_type(schema)
        if python and kind == "boolean":
            values = schema.get(
                "enum", [schema["const"]] if "const" in schema else [True, False]
            )
            return "(" + " | ".join(_q("True" if v else "False") for v in values) + ")"
        if python and kind == "null":
            return '"None"'
        if kind == "enum" and not python:
            values = schema.get("enum", [schema.get("const")])
            return "(" + " | ".join(_q(v) for v in values) + ") " + lit(close)
        if kind == "string" and not python:
            # stop at the exact closing delimiter, retaining embedded newlines
            key = f"text_{len(text_rules)}"
            lo, hi = schema.get("minLength", 0), schema.get("maxLength", "")
            bounded = f"/(.|\\n){{{lo},{hi}}}/"
            if "pattern" in schema:
                pattern = schema["pattern"]
                begin, end = pattern.startswith("^"), pattern.endswith("$")
                pattern = pattern.removeprefix("^").removesuffix("$")
                expression = (
                    ("" if begin else "(.|\\n)*")
                    + "(?:"
                    + pattern
                    + ")"
                    + ("" if end else "(.|\\n)*")
                )
                bounded += " & /" + expression.replace("/", "\\/") + "/"
            closing = lit(close)
            if closing != _q(close):
                # Special tokens are not UTF-8 text and cannot be regex suffixes.
                text_rules.append(f"{key}: {bounded} {closing}")
            else:
                text_rules.append(f"{key}[suffix={_q(close)}]: {bounded}")
            return key
        return js(schema) + ("" if python else " " + lit(close))

    rules = []
    branches = []
    for i, spec in enumerate(specs):
        if only is not None and spec.name != only:
            continue
        name, schema = spec.name, spec.parameters
        key = f"call_{i}"
        family = fmt.name
        if family in ("hermes", "yunshu_json", "llama3_json"):
            call_schema = {
                "type": "object",
                "properties": {
                    "name": {"const": name},
                    "arguments": schema,
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
            body = js(call_schema)
            envelope = (
                (lit(fmt.start) + " " if fmt.start else "")
                + body
                + (" " + lit(fmt.end) if fmt.end else "")
            )
        elif family == "harmony":
            channel = '("commentary" | "analysis")'
            envelope = f"({lit(fmt.start)})? ({_q(' to=' + name)} {lit('<|channel|>')} {channel} | {lit('<|channel|>')} {channel} {_q(' to=' + name)}) {lit('<|message|>')} {js(schema)} {lit(fmt.end)}"
        elif family == "mistral":
            call_schema = {
                "type": "object",
                "properties": {"name": {"const": name}, "arguments": schema},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
            envelope = js(call_schema)
        elif family == "kimi_k2":
            envelope = f"{lit('<|tool_call_begin|>')} {_q('functions.' + name + ':0')} {lit('<|tool_call_argument_begin|>')} {js(schema)} {lit('<|tool_call_end|>')}"
        elif family == "deepseek":
            envelope = f"{lit('<｜tool▁call▁begin｜>')} {_q(name)} {lit('<｜tool▁sep｜>')} {js(schema)} {lit('<｜tool▁call▁end｜>')}"
        elif family in (
            "glm47",
            "deepseek_v32",
            "deepseek_v4",
            "llama3_pythonic",
            "pythonic",
        ):
            fields = []
            required = schema.get("required", [])
            props = schema.get("properties", {})
            for k, prop in props.items():
                if family == "glm47":
                    part = f"{lit('<arg_key>')} {_q(k)} {lit('</arg_key>')} {lit('<arg_value>')} {value(prop, '</arg_value>')}"
                elif family.startswith("deepseek"):
                    flag = (
                        "true" if _schema_type(prop) in ("string", "enum") else "false"
                    )
                    part = f"{lit(chr(60) + '｜DSML｜parameter name=' + json.dumps(k) + ' string=' + json.dumps(flag) + chr(62))} {value(prop, '</｜DSML｜parameter>')}"
                else:
                    part = f"{_q(k + '=')} {value(prop, '', python=True)}"
                if family in ("llama3_pythonic", "pythonic"):
                    # Fixed schema order, optional keys can be omitted without dangling commas.
                    fields.append(part)
                else:
                    fields.append(part if k in required else f"({part})?")
            if family == "glm47":
                envelope = (
                    f"{lit(fmt.start)} {_q(name)} "
                    + " ".join(fields)
                    + f" {lit(fmt.end)}"
                )
            elif family in ("llama3_pythonic", "pythonic"):
                # Linear grammar DAG: optional kwargs can appear or be omitted
                # without a dangling comma or enumerating 2**N subsets.
                n = len(fields)
                rules.extend([f"args_{i}_{n}_first:", f"args_{i}_{n}_after:"])
                for j, (param, part) in enumerate(zip(props, fields, strict=True)):
                    if not param.isidentifier():
                        raise ValueError("Python tool parameter is not an identifier")
                    first = f"{part} args_{i}_{j + 1}_after"
                    after = f'"," {part} args_{i}_{j + 1}_after'
                    if param not in required:
                        first += f" | args_{i}_{j + 1}_first"
                        after += f" | args_{i}_{j + 1}_after"
                    rules.extend(
                        [f"args_{i}_{j}_first: {first}", f"args_{i}_{j}_after: {after}"]
                    )
                envelope = _q(name + "(") + f" args_{i}_0_first " + '")"'

            else:
                envelope = (
                    lit('<｜DSML｜invoke name="' + name + '">')
                    + " "
                    + " ".join(fields)
                    + " "
                    + lit("</｜DSML｜invoke>")
                )
        else:
            raise ValueError(f"unsupported native grammar: {family}")
        rules.append(f"{key}: {envelope}")
        branches.append(key)
    if not branches:
        raise ValueError("no tool matches forced choice")
    union = " | ".join(branches)
    repeat = ' ("," call)*' if parallel else ""
    family = fmt.name
    if family in ("mistral", "llama3_pythonic", "pythonic"):
        start = (
            (lit(fmt.start) + " " if fmt.start else "")
            + '"[" call'
            + repeat
            + ' "]"'
            + (" " + lit(fmt.end) if fmt.end else "")
        )
    elif family in ("kimi_k2", "deepseek", "deepseek_v32", "deepseek_v4"):
        start = (
            lit(fmt.start)
            + " call"
            + (" call*" if parallel else "")
            + " "
            + lit(fmt.end)
        )
    elif family == "llama3_json":
        start = "call"
        if _token_id(tokenizer, "<|python_tag|>") is not None:
            start = f"({lit('<|python_tag|>')})? call"
    else:
        start = "call" + (" call*" if parallel else "")
    return "\n".join(
        [
            '%llguidance {"ignore_once": true}',
            "%ignore /[ \\t\\n\\r]{1,2}/",
            "start: " + start,
            "call: " + union,
            *rules,
            *text_rules,
        ]
    )
