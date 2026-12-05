"""The official Qwen4 chat protocol is the qwen4_moe family's chat encoder (vendored Python renderer, string output)."""

import json

import pytest

from yunshu_engine.arch import registry
from yunshu_engine.arch.qwen4 import qwen4_chat as chat

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "w",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
USER = [{"role": "user", "content": "hi"}]


def test_registry_hands_the_family_its_encoder():
    assert registry.chat_encoder("qwen4_moe") is chat
    # the preview ships a Jinja template
    assert registry.chat_encoder("qwen4_exp") is None


def test_generation_prompt_ends_with_the_open_think_block():
    text = chat.render(USER, add_generation_prompt=True)
    assert text == (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>"
    )


def test_thinking_off_prefills_the_empty_think_block():
    text = chat.render(USER, add_generation_prompt=True, enable_thinking=False)
    assert text.startswith(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
    )
    assert text.endswith("<|im_start|>assistant\n<think></think>")


@pytest.mark.parametrize(
    ("asked", "rung"),
    [
        ("low", "low"),
        ("minimal", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("none", "off"),
    ],
)
def test_reasoning_effort_maps_onto_the_four_rungs(asked, rung):
    text = chat.render(USER, add_generation_prompt=True, reasoning_effort=asked)
    assert f"Reasoning effort is set to {rung}." in text
    assert text.endswith("<think></think>" if rung == "off" else "<think>")


def test_disabled_thinking_wins_over_an_effort_the_encoder_would_refuse():
    text = chat.render(
        USER, add_generation_prompt=True, enable_thinking=False, reasoning_effort="high"
    )
    assert "Reasoning effort is set to off." in text
    with pytest.raises(ValueError, match="reasoning_effort"):
        chat.render(USER, reasoning_effort="extreme")


def test_tools_and_tool_round_trip():
    msgs = [
        {"role": "system", "content": "Be brief."},
        USER[0],
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "think",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ]
    text = chat.render(msgs, tools=TOOLS, add_generation_prompt=True)
    assert "<tools>\n" + json.dumps(TOOLS[0]) + "\n</tools>" in text
    assert (
        "<think>think</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        in text
    )
    assert "<|im_start|>tool\nsunny\n<|im_end|>\n<|im_start|>assistant\n<think>" in text
    # the effort line, then the caller's system message with the tools block
    assert text.count("<|im_start|>system") == 2
    assert "Be brief." in text and text.index("# Tools") < text.index("Be brief.")


def test_history_reasoning_can_be_dropped_before_the_last_user_turn():
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "secret"},
        {"role": "user", "content": "c"},
    ]
    assert "secret" in chat.render(msgs, add_generation_prompt=True)
    assert "secret" not in chat.render(
        msgs, add_generation_prompt=True, preserve_thinking=False
    )


def test_continue_final_message_leaves_the_turn_open():
    msgs = [*USER, {"role": "assistant", "content": "Sure, "}]
    text = chat.render(msgs, continue_final_message=True)
    assert (
        text.endswith("<think></think>Sure,")
        and "<|im_end|>\n<|im_start|>assistant" in text
    )
    with pytest.raises(ValueError):
        chat.render(msgs, continue_final_message=True, add_generation_prompt=True)
    with pytest.raises(ValueError, match="end with an assistant"):
        chat.render(USER, continue_final_message=True)


def test_media_parts_become_the_vision_placeholders():
    msgs = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "what?"}],
        }
    ]
    assert "<|vision_start|><|image_pad|><|vision_end|>what?<|im_end|>" in chat.render(
        msgs
    )


def test_install_replaces_a_shipped_template():
    class Tok:
        chat_template = "{{ shipped }}"

    t = Tok()
    assert chat.install(t) is True
    assert t._chat_template is chat.render and t.has_chat_template
    assert (
        "enable_thinking" in t.chat_template and "reasoning_effort" in t.chat_template
    )


def test_vendored_encoder_is_the_pinned_upstream_file():
    import hashlib
    from pathlib import Path

    from yunshu_engine._vendor.qwen4 import encoding

    src = Path(encoding.__file__).read_bytes()
    head, _, body = src.partition(b"# mypy: ignore-errors\n")
    sha = next(
        line.split()[-1]
        for line in head.decode().splitlines()
        if "Original SHA256" in line
    )
    assert hashlib.sha256(body).hexdigest() == sha


def test_the_tool_parser_is_chosen_from_the_template_markers_and_reads_the_protocols_call():
    """Real checkpoint: the model emitted the protocol's call but the parser was the wrong one ('dropped an unreadable tool call')."""
    from yunshu_engine import tool_format

    class Tok:
        chat_template = chat.TEMPLATE_MARKERS

    fmt = tool_format.native_format(Tok())
    assert fmt is not None and fmt.name == "qwen3_coder"
    calls = fmt.parse(
        "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n",
        [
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
        ],
    )
    assert calls == [
        {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}
    ]


def test_install_leaves_the_processors_own_tokenizer_alone():
    class Tok:
        pass

    class Proc:
        tokenizer = object()

    proc = Proc()
    original = proc.tokenizer
    assert chat.install(Tok(), proc)
    assert proc.tokenizer is original
