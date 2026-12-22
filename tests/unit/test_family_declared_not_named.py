"""A checkpoint's family behaviour comes from what it declares (model_type, chat template), not from its name."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import tool_format
from yunshu_engine.arch import registry

# every model_type prefix the generic TRAITS table serves -> (chat_encoder, adapt_messages, thinking_default,
# assistant_setting, mtp_head drafter, joint_head, prefill_chunk)
DECLARED = {
    "qwen3": ("", True, None, "", None, False, 0),
    "inkling": ("", True, None, "", None, False, 512),
    "inkling_mm_model": ("", True, None, "", None, False, 512),
    "glm4": ("", True, None, "", None, False, 0),
    "glm4_moe": ("", True, None, "", None, False, 0),
    "glm_ocr": ("", True, None, "", None, False, 0),
    "glm5_next": ("", True, None, "", "glm5_next_mtp", False, 0),
    "qwen3_5": ("", True, None, "", None, True, 0),
    "deepseek_v4": ("deepseek_v4_chat", False, None, "", None, False, 0),
    "gemma4": ("", True, False, "YUNSHU_GEMMA4_ASSISTANT", None, False, 0),
    "gemma4_text": ("", True, False, "YUNSHU_GEMMA4_ASSISTANT", None, False, 0),
    "gemma4_unified": ("", True, False, "YUNSHU_GEMMA4_ASSISTANT", None, False, 0),
    "gemma3": ("", True, None, "", None, False, 0),
}


@pytest.mark.parametrize("model_type", sorted(DECLARED))
def test_traits_by_model_type_alone(model_type: str) -> None:
    t = registry.traits(model_type)
    head = t.mtp_head.drafter if t.mtp_head else None
    got = (
        t.chat_encoder,
        t.adapt_messages,
        t.thinking_default,
        t.assistant_setting,
        head,
        t.joint_head,
        t.prefill_chunk,
    )
    assert got == DECLARED[model_type]


@pytest.mark.parametrize("name", ["gemma-4-e4b-it", "GLM-4.7-4bit", "my-glm-finetune"])
def test_a_model_name_selects_no_family_behaviour(name: str) -> None:
    assert registry.traits("llama", name.lower()) == registry.traits("llama")
    assert not registry.declares("llama", name.lower())


def _tok(template: str, name: str) -> SimpleNamespace:
    return SimpleNamespace(chat_template=template, name_or_path=name)


@pytest.mark.parametrize("name", ["/m/GLM-4.7-4bit", "/m/renamed"])
def test_the_template_picks_the_tool_format_whatever_the_name(name: str) -> None:
    glm = "<tool_call>{{ f }}<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>"
    hermes = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'
    assert tool_format.native_format(_tok(glm, name)) is tool_format.GLM
    assert tool_format.native_format(_tok(hermes, name)) is tool_format.HERMES
