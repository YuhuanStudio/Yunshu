"""Forced native tool envelopes compiled by llguidance.

The argument schema belongs to each named branch, including parallel calls.
Byte markers also work when a tokenizer splits them over several tokens.
"""

from __future__ import annotations

import json
import re
from typing import Any, cast

from yunshu_engine.arch import formats

QUOTE_TOKEN = (
    '<|"|>'  # a string delimiter that is a single special token (Gemma 4's call format)
)


def _row(family: str) -> dict[str, str]:
    """The grammar shape of a tool family (arch/formats/tool_family_shapes.py TABLE)."""
    # the checkpoint's own declaration (ToolFormat.meta), not a table row
    if family == "response_template":
        return {"call": "framed_json", "start": "call"}
    row = formats.table("tool_family_shapes").get(family)
    if row is None:
        raise ValueError(f"unsupported native grammar: {family}")
    return cast(dict[str, str], row)


def build_native_grammar(
    specs: Any, fmt: Any, tokenizer: Any, *, only: str | None, parallel: bool
) -> str:
    from .tool_call_grammar import _q, _schema_type, _token_id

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
    # the root definitions of the tool being written: a property's own schema does not carry them
    defs: dict[str, dict] = {}

    def value(schema: dict, close: str, *, python: bool = False) -> str:
        if defs and isinstance(schema, dict) and '"$ref"' in json.dumps(schema):
            schema = {**schema, **defs}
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

    rules: list[str] = []
    quote_tok = lit(QUOTE_TOKEN)

    def any_value() -> str:
        """Any value in Gemma's call syntax: what a schema that names no type the grammar writes allows."""
        if "any_value: " not in "".join(rules):
            string = value({"type": "string"}, QUOTE_TOKEN)
            rules.extend(
                [
                    f'any_value: {quote_tok} {string} | /-?[0-9]+(\\.[0-9]+)?([eE][+-]?[0-9]+)?/ | "true" | "false" | "null" '
                    "| any_object | any_array",
                    'any_object: "{" (any_pair ("," any_pair)*)? "}"',
                    'any_pair: /[^:{}<>,\\n\\[\\]"]+/ ":" any_value',
                    'any_array: "[" (any_value ("," any_value)*)? "]"',
                ]
            )
        return "any_value"

    def definition(ref: Any) -> str:
        """The rule of a local ``$ref`` (one per definition, so a recursive one refers to itself)."""
        parts = str(ref).split("/")
        target = defs.get(parts[1], {}).get(parts[-1]) if len(parts) == 3 else None
        if parts[0] != "#" or not isinstance(target, dict):
            return any_value()
        key = f"def{len(definitions)}" if ref not in definitions else definitions[ref]
        if ref not in definitions:
            definitions[ref] = key
            body = quoted_value(target, key)
            rules.append(f"{key}: {body}")
        return key

    definitions: dict[str, str] = {}

    def quoted_value(schema: dict, path: str) -> str:
        """One value in Gemma's call syntax: <|"|>strings<|"|>, bare numbers / true / false / null,
        {key:value,...} objects with sorted keys (the chat template's order) and [a,b] arrays. A schema that names no
        type (or several) is still a tool's to call: it takes any value of them."""
        if not isinstance(schema, dict):
            return any_value()
        if "$ref" in schema:
            return definition(schema["$ref"])
        union = schema.get("anyOf") or schema.get("oneOf")
        if union:
            return (
                "("
                + " | ".join(
                    quoted_value(v, f"{path}u{u}") for u, v in enumerate(union)
                )
                + ")"
            )
        types = schema.get("type")
        if isinstance(types, list) and len(types) > 1:
            return (
                "("
                + " | ".join(
                    quoted_value({**schema, "type": t}, f"{path}t{n}")
                    for n, t in enumerate(types)
                )
                + ")"
            )
        kind = _schema_type(schema)
        if kind is None and isinstance(schema.get("enum"), list) and schema["enum"]:
            return (
                "("
                + " | ".join(
                    f"{quote_tok} {_q(v)} {quote_tok}"
                    if isinstance(v, str)
                    else _q(json.dumps(v))
                    for v in schema["enum"]
                )
                + ")"
            )
        if kind in ("string", "enum"):
            return f"{quote_tok} {value(schema, QUOTE_TOKEN)}"
        if kind == "integer":
            return "/-?[0-9]+/"
        if kind == "number":
            return "/-?[0-9]+(\\.[0-9]+)?([eE][+-]?[0-9]+)?/"
        if kind == "boolean":
            return '("true" | "false")'
        if kind == "null":
            return '"null"'
        if kind == "object":
            if (
                not schema.get("properties")
                and schema.get("additionalProperties") is not False
            ):
                any_value()
                return "any_object"
            return quoted_object(schema, path)
        if kind == "array":
            if not isinstance(schema.get("items"), dict):
                any_value()
                return "any_array"
            item = quoted_value(schema["items"], path + "i")
            rules.append(f"{path}_item: {item}")
            return f'"[" ({path}_item ("," {path}_item)*)? "]"'
        return any_value()

    def quoted_object(schema: dict, path: str) -> str:
        props = schema.get("properties") or {}
        required = set(schema.get("required", []))
        keys = sorted(props)
        if not keys:
            return '"{" "}"'
        n = len(keys)
        # a linear DAG over the sorted keys: optional keys can be left out with no dangling comma
        rules.extend([f"{path}_{n}_first:", f"{path}_{n}_after:"])
        for j, k in enumerate(keys):
            part = f"{_q(k + ':')} {quoted_value(props[k], f'{path}_{j}')}"
            first = f"{part} {path}_{j + 1}_after"
            after = f'"," {part} {path}_{j + 1}_after'
            if k not in required:
                first += f" | {path}_{j + 1}_first"
                after += f" | {path}_{j + 1}_after"
            rules.extend([f"{path}_{j}_first: {first}", f"{path}_{j}_after: {after}"])
        return f'"{{" {path}_0_first "}}"'

    branches = []
    for i, spec in enumerate(specs):
        if only is not None and spec.name != only:
            continue
        name, schema = spec.name, spec.parameters
        defs.clear()
        definitions.clear()
        defs.update(
            {
                k: schema[k]
                for k in ("$defs", "definitions")
                if isinstance(schema.get(k), dict)
            }
        )
        key = f"call_{i}"
        family = fmt.name
        row = _row(family)
        if row["call"] == "tagged_json":
            call_schema = {
                "type": "object",
                "properties": {
                    "name": {"const": name},
                    "arguments": schema,
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
                **defs,
            }
            body = js(call_schema)
            envelope = (
                (lit(fmt.start) + " " if fmt.start else "")
                + body
                + (" " + lit(fmt.end) if fmt.end else "")
            )
        elif row["call"] == "framed_json":
            meta = fmt.meta
            call_schema = {
                "type": "object",
                "properties": {
                    meta["name_key"]: {"const": name},
                    meta["args_key"]: schema,
                },
                "required": [meta["name_key"], meta["args_key"]],
                "additionalProperties": False,
                **defs,
            }
            envelope = (
                (
                    lit(meta["header"]) + " " + _q(name) + " "
                    if meta.get("header")
                    else ""
                )
                + f"{lit(fmt.start)} {js(call_schema)}"
                + (" " + lit(meta["close"]) if meta.get("close") else "")
            )
        elif row["call"] == "channel":
            channel = '("commentary" | "analysis")'
            envelope = f"({lit(fmt.start)})? ({_q(' to=' + name)} {lit('<|channel|>')} {channel} | {lit('<|channel|>')} {channel} {_q(' to=' + name)}) {lit('<|message|>')} {js(schema)} {lit(fmt.end)}"
        elif row["call"] == "bare_json":
            call_schema = {
                "type": "object",
                "properties": {"name": {"const": name}, "arguments": schema},
                "required": ["name", "arguments"],
                "additionalProperties": False,
                **defs,
            }
            envelope = js(call_schema)
        elif row["call"] == "section":
            envelope = f"{lit('<|tool_call_begin|>')} {_q('functions.' + name + ':0')} {lit('<|tool_call_argument_begin|>')} {js(schema)} {lit('<|tool_call_end|>')}"
        elif row["call"] == "fence_call":
            envelope = f"{lit('<｜tool▁call▁begin｜>')} {_q(name)} {lit('<｜tool▁sep｜>')} {js(schema)} {lit('<｜tool▁call▁end｜>')}"
        elif row["call"] == "quoted_call":
            envelope = (
                lit(fmt.start)
                + " "
                + _q("call:" + name)
                + " "
                + quoted_object(schema, f"g{i}")
                + " "
                + lit(fmt.end)
            )
        elif row["call"] in ("xml_call", "dsml_call", "python_call"):
            fields = []
            required = schema.get("required", [])
            props = schema.get("properties", {})
            for k, prop in props.items():
                if row["args"] == "xml":
                    part = f"{lit('<arg_key>')} {_q(k)} {lit('</arg_key>')} {lit('<arg_value>')} {value(prop, '</arg_value>')}"
                elif row["args"] == "dsml":
                    flag = (
                        "true" if _schema_type(prop) in ("string", "enum") else "false"
                    )
                    part = f"{lit(chr(60) + '｜DSML｜parameter name=' + json.dumps(k) + ' string=' + json.dumps(flag) + chr(62))} {value(prop, '</｜DSML｜parameter>')}"
                else:
                    part = f"{_q(k + '=')} {value(prop, '', python=True)}"
                if row["args"] == "python":
                    # Fixed schema order, optional keys can be omitted without dangling commas.
                    fields.append(part)
                else:
                    fields.append(part if k in required else f"({part})?")
            if row["call"] == "xml_call":
                envelope = (
                    f"{lit(fmt.start)} {_q(name)} "
                    + " ".join(fields)
                    + f" {lit(fmt.end)}"
                )
            elif row["call"] == "python_call":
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
        elif row["call"] == "param_call":
            # MiniCPM 5 spells every argument as its own element, with no separator between the
            # functions themselves:
            #     <function name="X"><param name="k">v</param></function>
            # A string value stops at the exact closing marker, so a value that has to contain "<" or
            # "&" is written raw; the format's own CDATA escape is deliberately not offered — the
            # grammar would have to choose per value and the reader would keep the markers.
            fields = []
            required = schema.get("required", [])
            for k, prop in schema.get("properties", {}).items():
                part = (
                    f"{lit('<param name=' + json.dumps(k) + '>')} "
                    f"{value(prop, '</param>')}"
                )
                fields.append(part if k in required else f"({part})?")
            envelope = (
                lit("<function name=" + json.dumps(name) + ">")
                + " "
                + " ".join(fields)
                + " "
                + lit("</function>")
            )
        else:
            raise ValueError(f"unsupported native grammar: {family}")
        rules.append(f"{key}: {envelope}")
        branches.append(key)
    if not branches:
        raise ValueError("no tool matches forced choice")
    union = " | ".join(branches)
    repeat = ' ("," call)*' if parallel else ""
    row = _row(fmt.name)
    if row["start"] == "bracket":
        start = (
            (lit(fmt.start) + " " if fmt.start else "")
            + '"[" call'
            + repeat
            + ' "]"'
            + (" " + lit(fmt.end) if fmt.end else "")
        )
    elif row["start"] == "sum":
        start = (
            lit(fmt.start)
            + " call"
            + (" call*" if parallel else "")
            + " "
            + lit(fmt.end)
        )
    elif row["start"] == "python_tag":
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
