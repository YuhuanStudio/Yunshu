"""Tools and a response format in one request: one whole-reply grammar ``start: tool_calls | schema_reply``.

The OpenAI and Anthropic references allow both. The model may call a tool, and when it answers the user the
reply follows the schema. ``tool_calls`` is the family's forced tool-call grammar (the one a forced
``tool_choice`` uses), ``schema_reply`` the response format's JSON schema. A reply is one branch or the
other; the first token picks it (the tool-call marker, or the schema's first character).
"""

from __future__ import annotations

import json
from typing import Any, cast

#: the response-format shapes the union can hold (a JSON schema, or ``json_object``)
_GRAMMAR_TYPES = ("regex", "choice", "cfg")


def schema_of(spec: Any) -> dict | None:
    """The JSON schema of a ``json_schema`` constraint spec (``json_object`` is any object); None for
    a regex / choice / cfg grammar, which the union does not express."""
    if isinstance(spec, str) and spec == "json_object":
        return {"type": "object"}
    if isinstance(spec, dict) and spec.get("type") not in _GRAMMAR_TYPES:
        return spec
    return None


def unsupported_reason(spec: Any) -> str | None:
    """Why ``spec`` cannot join a tool grammar (None: it can)."""
    from . import settings
    from .structural_tag import is_lazy_constraint

    if is_lazy_constraint(spec):
        return None  # a lazy structural tag already coexists with free tool calls
    if settings.get("YUNSHU_JSON_SCHEMA_ENGINE") == "inhouse":
        return (
            "the in-house JSON schema engine cannot express a tool call next to a schema reply; "
            "use YUNSHU_JSON_SCHEMA_ENGINE=llguidance"
        )
    if schema_of(spec) is None:
        return "a regex, choice or cfg grammar cannot be combined with tools (use a JSON schema)"
    return None


def union_lark(tool_lark: str, schema: dict) -> str:
    """``tool_lark`` (a forced tool-call grammar, whose entry is ``start:``) and ``schema`` as one grammar."""
    from .grammar_compile import schema_source

    lines = tool_lark.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("start:"):
            lines[i] = "tool_calls:" + line[len("start:") :]
            break
    else:
        raise ValueError("tool grammar has no start rule")
    # llguidance options (`%llguidance {...}`) must stay the first lines of the grammar
    head = [ln for ln in lines if ln.startswith("%llguidance")]
    rest = [ln for ln in lines if not ln.startswith("%llguidance")]
    return "\n".join(
        [
            *head,
            "start: tool_calls | schema_reply",
            *rest,
            f"schema_reply: %json {schema_source(schema)}",
            "",
        ]
    )


def union_spec(engine: Any, tools: Any, spec: Any, parallel: bool) -> dict:
    """The ``{"type": "cfg"}`` constraint spec that holds a tool call or a ``spec`` reply (cached per engine)."""
    from . import tool_call_grammar as tcg

    schema = schema_of(spec)
    cache = engine.__dict__.setdefault("_union_specs", {})
    key = (
        tcg.grammar_key(tools, "required", parallel)
        + "|"
        + json.dumps(schema, sort_keys=True, default=str)
    )
    hit = cache.get(key)
    if hit is None:
        tok = engine._tokenizer
        grammar = tcg.compile_tool_grammar(
            tools,
            tok,
            tcg.engine_vocab_width(engine, tok),
            tool_choice="required",
            parallel=parallel,
            stop_ids=engine._get_eos_ids(),
        )
        if grammar is None:
            raise ValueError(
                "tools together with a response format need the model's tool-call grammar, "
                "which cannot compile for this model and tool set"
            )
        if len(cache) >= 8:
            cache.pop(next(iter(cache)))
        hit = cache[key] = {
            "type": "cfg",
            "grammar": union_lark(grammar.lark, schema or {"type": "object"}),
        }
    return cast(dict, hit)
