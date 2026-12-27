"""Independent native template renderers and byte-token grammar probes (no model loads)."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

from llguidance import LLMatcher, LLTokenizer, TokenizerWrapper

from tests.support.structural_tag_support import ByteTokenizer
from yunshu_engine import tool_call_grammar as tcg
from yunshu_engine import tool_format as tf
from yunshu_engine.tool_family_grammar import build_native_grammar

FAMILIES = (
    "qwen3_coder",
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
    "gemma4",
)


class WireTokenizer(ByteTokenizer):
    markers = ["<tool_call>", "</tool_call>"]
    tokens = ByteTokenizer.tokens[:256] + [m.encode() for m in markers] + [b"<eos>"]
    special_token_ids = [256, 257]
    eos_token_id = 258

    def __call__(self, text):
        raw = text if isinstance(text, bytes) else text.encode()
        result = []
        while raw:
            for i, marker in enumerate(self.markers):
                if raw.startswith(marker.encode()):
                    result.append(256 + i)
                    raw = raw[len(marker) :]
                    break
            else:
                result.append(raw[0])
                raw = raw[1:]
        return result


WIRE = WireTokenizer()
HF = SimpleNamespace(
    convert_tokens_to_ids=lambda t: {
        m: 256 + i for i, m in enumerate(WIRE.markers)
    }.get(t)
)


def native_format(family):
    for fmt in (
        tf.HERMES,
        tf.INJECTED_JSON,
        tf.LLAMA_JSON,
        tf.HARMONY,
        tf.MISTRAL,
        tf.KIMI,
        tf.DEEPSEEK,
        tf.GLM,
        tf.DSML,
        tf.DSML_V4,
        tf.PYTHONIC,
        tf.PYTHONIC_TAGGED,
    ):
        if fmt.name == family:
            return fmt
    fmt = tf._upstream(family)
    assert fmt is not None, family
    return fmt


def case(seed):
    rng = random.Random(seed)
    # Schema order is the native template order (Gemma sorts it when rendering).
    props = {"city": {"type": "string"}, "days": {"type": "integer"}}
    args = {
        "city": rng.choice(
            [
                "Taipei",
                "台北",
                'say "hi"',
                "a\\b",
                "a\nb",
                "null",
                "true",
                "123",
                "",
                " spaced ",
            ]
        ),
        "days": rng.randint(-100, 100),
    }
    if rng.choice([True, False]):
        props["meta"] = {
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["tags"],
            "additionalProperties": False,
        }
        args["meta"] = {"tags": ["one", "二"]}
    props["note"] = {"type": "string"}
    if rng.choice([True, False]):
        args["note"] = "optional"
    return {
        "type": "object",
        "properties": props,
        "required": ["city", "days"],
        "additionalProperties": False,
    }, args


def gemma(value):
    if isinstance(value, str):
        return '<|"|>' + value + '<|"|>'
    if isinstance(value, dict):
        return (
            "{" + ",".join(k + ":" + gemma(v) for k, v in sorted(value.items())) + "}"
        )
    if isinstance(value, list):
        return "[" + ",".join(gemma(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def render(
    family,
    args,
    *,
    name="weather",
    duplicate=False,
    wrong_type=False,
    wrong_quote=False,
):
    """Render the native template, optionally corrupting its first string field."""
    pairs = list(args.items())
    if duplicate:
        pairs.insert(1, ("city", "other"))
    if wrong_type:
        pairs[0] = ("city", 7)

    def js(v):
        return json.dumps(v, ensure_ascii=False)

    json_args = "{" + ",".join(js(k) + ":" + js(v) for k, v in pairs) + "}"
    call_json = '{"name":' + js(name) + ',"arguments":' + json_args + "}"
    fmt = native_format(family)
    if family == "qwen3_coder":
        fields = "".join(
            "<parameter="
            + k
            + ">\n"
            + (v if isinstance(v, str) else js(v))
            + "\n</parameter>\n"
            for k, v in pairs
        )
        body = "<function=" + name + ">\n" + fields + "</function>\n"
    elif family in ("deepseek_v32", "deepseek_v4"):
        fields = "".join(
            '<｜DSML｜parameter name="'
            + k
            + '" string="'
            + ("true" if isinstance(v, str) else "false")
            + '">'
            + (v if isinstance(v, str) else js(v))
            + "</｜DSML｜parameter>"
            for k, v in pairs
        )
        body = '<｜DSML｜invoke name="' + name + '">' + fields + "</｜DSML｜invoke>"
    elif family == "glm47":
        body = name + "".join(
            "<arg_key>"
            + k
            + "</arg_key><arg_value>"
            + (v if isinstance(v, str) else js(v))
            + "</arg_value>"
            for k, v in pairs
        )
    elif family in ("llama3_pythonic", "pythonic"):
        body = "[" + name + "(" + ",".join(k + "=" + js(v) for k, v in pairs) + ")]"
    elif family == "gemma4":
        body = (
            "call:"
            + name
            + "{"
            + ",".join(k + ":" + gemma(v) for k, v in sorted(pairs))
            + "}"
        )
    elif family == "deepseek":
        body = (
            "<｜tool▁call▁begin｜>"
            + name
            + "<｜tool▁sep｜>"
            + json_args
            + "<｜tool▁call▁end｜>"
        )
    elif family == "kimi_k2":
        body = (
            "<|tool_call_begin|>functions."
            + name
            + ":0<|tool_call_argument_begin|>"
            + json_args
            + "<|tool_call_end|>"
        )
    elif family == "harmony":
        body = " to=" + name + "<|channel|>commentary<|message|>" + json_args
    elif family == "mistral":
        body = "[" + call_json + "]"
    else:
        body = call_json
    text = fmt.start + body + fmt.end
    if wrong_quote:
        if family == "qwen3_coder":
            text = text.replace("<parameter=city>", '<parameter="city">', 1)
        elif family in ("deepseek_v32", "deepseek_v4"):
            text = text.replace('name="city"', "name='city'", 1)
        elif family == "glm47":
            text = text.replace(
                "<arg_key>city</arg_key>", '<arg_key>"city"</arg_key>', 1
            )
        elif family == "gemma4":
            text = text.replace('<|"|>', '"', 1)
        else:
            text = text.replace(js(args["city"]), "'" + args["city"] + '"', 1)
    return text


def source(family, schema, *, parallel=True, specs=None):
    specs = specs or [tcg.ToolSpec("weather", schema)]
    if family == "qwen3_coder":
        return tcg.build_xml_grammar(
            specs,
            start_id=256,
            end_id=257,
            text_specials=[256, 257],
            validate_json=tcg._valid_json_schema(LLTokenizer(TokenizerWrapper(WIRE))),
            forced=True,
            parallel=parallel,
        )
    if family in ("hermes", "yunshu_json"):
        return tcg.build_json_grammar(
            specs, start_id=256, end_id=257, forced=True, parallel=parallel
        )
    return build_native_grammar(
        specs, native_format(family), HF, only=None, parallel=parallel
    )


def accepts(grammar, text, tokenizer=None):
    tokenizer = tokenizer or LLTokenizer(TokenizerWrapper(WIRE))
    matcher = LLMatcher(tokenizer, grammar)
    assert not matcher.get_error(), matcher.get_error()
    return all(matcher.consume_token(t) for t in WIRE(text)) and matcher.is_accepting()


def two_calls(family, args, second=None, *, missing_separator=False):
    first = render(family, args)
    second = render(family, second or {**args, "city": "second"})
    fmt = native_format(family)
    if family in ("llama3_pythonic", "pythonic", "mistral"):
        prefix, suffix = fmt.start + "[", "]" + fmt.end
        left = first[len(prefix) : -len(suffix)]
        right = second[len(prefix) : -len(suffix)]
        return prefix + left + ("" if missing_separator else ",") + right + suffix
    if family in ("kimi_k2", "deepseek", "deepseek_v32", "deepseek_v4"):
        left = first[len(fmt.start) : -len(fmt.end)]
        right = second[len(fmt.start) : -len(fmt.end)]
        if missing_separator:
            closer = {
                "kimi_k2": "<|tool_call_end|>",
                "deepseek": "<｜tool▁call▁end｜>",
            }.get(family, "</｜DSML｜invoke>")
            left = left.removesuffix(closer)
        return fmt.start + left + right + fmt.end
    if missing_separator:
        return first.removesuffix(fmt.end) + second.removeprefix(fmt.start)
    return first + second
