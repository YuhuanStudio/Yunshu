"""A framed-message family (Inkling-2) with no Yunshu family entry: everything comes from the checkpoint's response_template.

The event loop swallows the message header, the recipient and the text-kind marker, splits reasoning by its own kind and close, and
keeps the tool kind marker as the call's start; the tool format is the one the template declares."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.async_events import agen, drain  # noqa: E402
from tests.support.template_fixtures import FixtureTokenizer  # noqa: E402
from yunshu_engine import chat_profile, tool_format  # noqa: E402
from yunshu_engine.engine import Engine  # noqa: E402

HEADER, THINK, END, TEXT, TOOL, EOS = 10, 11, 12, 13, 14, 15
WORDS = {
    20: "need ",
    21: "tool",
    22: "get_weather",
    23: "Hello",
    24: ' {"name":"get_weather","args":{"city":"Paris"}}',
}


class Detok:
    last_segment = ""

    def reset(self):
        pass

    def add_token(self, t):
        self.last_segment = {TOOL: "<|content_invoke_tool_json|>"}.get(
            t, WORDS.get(t, "")
        )

    def finalize(self):
        self.last_segment = ""


class Tok:
    detokenizer = Detok()


def _events(tokens):
    @agen
    def aiter_tokens(ids, **kw):
        yield from tokens

    eng = SimpleNamespace(
        _tokenizer=Tok(),
        _config={},
        _batch_runner=SimpleNamespace(aiter_tokens=aiter_tokens),
        _get_eos_ids=lambda: [EOS],
        _generation_suppress_ids=lambda: [],
        _reasoning_markers=lambda: (
            THINK,
            END,
            "<|content_thinking|>",
            "<|end_message|>",
            False,
        ),
        _message_framing_ids=(HEADER, frozenset({TEXT}), TOOL),
        _tool_call_marker_id=lambda: None,
        _tool_guide=lambda spec, in_think: None,
        _build_text_constraint=lambda schema: None,
    )
    return drain(
        Engine._runner_events_impl(
            eng,
            mx.array([1]),
            max_tokens=50,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=None,
            stop=None,
            stop_token_ids=None,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            logit_bias=None,
            json_schema=None,
            enable_thinking=True,
            thinking_budget=None,
            cancel_event=None,
            stats=SimpleNamespace(finish_reason=None, stop_string_hit=False),
        )
    )


def _by_state(events):
    out = {"reasoning": "", "normal": ""}
    for text, _tok, state, *_ in events:
        out[state] += text
    return out


def test_frames_are_swallowed_reasoning_and_answer_split():
    got = _by_state(_events([HEADER, THINK, 20, 21, END, HEADER, TEXT, 23, END, EOS]))
    assert got == {"reasoning": "need tool", "normal": "Hello"}


def test_a_tool_message_keeps_its_kind_marker_and_drops_the_recipient():
    got = _by_state(_events([HEADER, THINK, 20, END, HEADER, 22, TOOL, 24, END, EOS]))
    assert got["reasoning"] == "need "
    assert (
        got["normal"]
        == '<|content_invoke_tool_json|> {"name":"get_weather","args":{"city":"Paris"}}'
    )


def test_the_tool_format_is_the_one_the_response_template_declares():
    tok = FixtureTokenizer("inkling2")
    tok.name_or_path = "any-name-at-all"
    fmt = tool_format.formats_for_tokenizer(tok)[0]
    assert (
        fmt.name == "response_template" and fmt.start == "<|content_invoke_tool_json|>"
    )
    text = '<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}'
    calls, rest = tool_format.parse_tool_output(
        text, tool_format.formats_for_tokenizer(tok), None, record=False
    )
    assert [c["name"] for c in calls] == ["get_weather"] and calls[0][
        "arguments"
    ] == '{"city": "Paris"}'
    assert rest == ""


def test_other_templates_keep_their_formats():
    tok = FixtureTokenizer("qwen3_8")
    tok.name_or_path = "qwen"
    assert tool_format.template_format(tok) is None
    assert tool_format.formats_for_tokenizer(tok)[0].name == "qwen3_coder"


def test_the_profile_of_a_checkpoint_dir_reads_the_response_template_from_tokenizer_config(
    tmp_path,
):
    import json

    rt = FixtureTokenizer("inkling2").response_template
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"response_template": rt})
    )
    bare = SimpleNamespace(
        chat_template="",
        response_template=None,
        get_added_vocab=lambda: FixtureTokenizer("inkling2").get_added_vocab(),
        all_special_tokens=[],
        apply_chat_template=lambda *a, **k: "",
    )
    profile = chat_profile.derive(bare, tmp_path)
    assert (
        profile.reasoning_open == "<|content_thinking|>"
        and profile.tool_syntax is not None
    )


def test_the_forced_call_grammar_is_the_frame_the_template_declares():
    from yunshu_engine.tool_call_grammar import normalize_tools
    from yunshu_engine.tool_family_grammar import build_native_grammar

    fixture = FixtureTokenizer("inkling2")
    fixture.name_or_path = "x"
    ids = {t: 1000 + i for i, t in enumerate(fixture.get_added_vocab())}

    class Tok:
        _tokenizer = fixture
        name_or_path = "x"
        unk_token_id = None

        def convert_tokens_to_ids(self, text):
            return ids.get(text)

        def encode(self, text, add_special_tokens=False):
            return [ids[text]] if text in ids else [7, 8]

    fmt = tool_format.formats_for_tokenizer(fixture)[0]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    grammar = build_native_grammar(
        normalize_tools(tools), fmt, Tok(), only="get_weather", parallel=False
    )
    header, kind, close = (
        ids["<|message_model|>"],
        ids["<|content_invoke_tool_json|>"],
        ids["<|end_message|>"],
    )
    assert (
        f"<[{header}]>" in grammar
        and f"<[{kind}]>" in grammar
        and f"<[{close}]>" in grammar
    )
    assert '"name": {"const": "get_weather"}' in grammar and '"args"' in grammar
