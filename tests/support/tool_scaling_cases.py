"""Native call envelopes used to probe damaged input, without loading a model."""

from tests.support.tool_grammar_cases import FAMILIES, native_format, render
from yunshu_engine import tool_format as tf

EXTRA_FAMILIES = (
    "json_message",
    "harmony_suffix",
    "phi4_mini",
    "json_tools",
    "cohere2_moe",
    "ergo",
    "inkling",
    "minimax_m2",
    "minimax_m3",
    "atem",
    "muse_spark",
    "longcat",
    "laguna",
    "minicpm5",
    "function_gemma",
    "kimi_k3",
    "response_template",
)
ALL_FAMILIES = (*FAMILIES, *EXTRA_FAMILIES)


def scaling_format(family):
    if family == "json_message":
        return tf.JSON_MESSAGE
    if family == "harmony_suffix":
        return tf.HARMONY_SUFFIX
    if family == "phi4_mini":
        return tf.PHI
    if family == "response_template":
        from tests.support.template_fixtures import FixtureTokenizer

        return tf.template_format(FixtureTokenizer("inkling2"))
    return native_format(family)


def scaling_wire(family):
    if family in FAMILIES:
        return render(family, {"city": "SENTINEL", "days": 1})
    fmt = scaling_format(family)
    obj = '{"name":"weather","arguments":{"city":"SENTINEL","days":1}}'
    if family in ("json_message", "json_tools", "ergo"):
        body = obj
    elif family == "harmony_suffix":
        body = 'to=weather<|message|>{"city":"SENTINEL","days":1}'
    elif family in ("phi4_mini", "cohere2_moe"):
        body = (
            "["
            + obj.replace('"name"', '"tool_name"').replace(
                '"arguments"', '"parameters"'
            )
            + "]"
            if family == "cohere2_moe"
            else "[" + obj + "]"
        )
    elif family in ("inkling", "response_template"):
        body = "weather<|content_invoke_tool_json|>" + obj.replace(
            '"arguments"', '"args"'
        )
        if family == "response_template":
            return fmt.meta["header"] + body + fmt.meta["close"]
    elif family == "minimax_m2":
        body = '<invoke name="weather"><parameter name="city">SENTINEL</parameter></invoke>'
    elif family in ("atem", "muse_spark"):
        body = '<atem:invoke name="weather"><atem:parameter name="city">SENTINEL</atem:parameter></atem:invoke>'
    elif family == "minimax_m3":
        ns = "]<]minimax[>["
        body = f'{ns}<invoke name="weather">{ns}<city>SENTINEL{ns}</city>{ns}</invoke>'
    elif family in ("longcat", "laguna"):
        tag = "longcat_" if family == "longcat" else ""
        body = f"weather<{tag}arg_key>city</{tag}arg_key><{tag}arg_value>SENTINEL</{tag}arg_value>"
    elif family == "minicpm5":
        body = '<function name="weather"><param name="city">SENTINEL</param></function>'
        return body
    elif family == "function_gemma":
        body = "call:weather{city:<escape>SENTINEL<escape>}"
    elif family == "kimi_k3":
        body = '<|open|>call tool="weather" index="1"<|sep|><|open|>argument key="city" type="string"<|sep|>SENTINEL<|close|>argument<|sep|><|close|>call<|sep|>'
    else:
        raise ValueError(family)
    return fmt.start + body + fmt.end
