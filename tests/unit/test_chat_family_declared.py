"""The message adapter and reasoning parser follow what the checkpoint declares; the name only when it declares nothing.

One row per listed family: (directory name, ``model_type``, template marker). "Today" is the choice by name alone. A row
may differ from it only if it is named in ``TODAY_IS_WRONG``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import jinja2
import pytest

from yunshu_engine import message_adapter, reasoning_parser

# name, model_type, a marker the family's chat template writes, adapter, parser
FAMILIES = [
    ("gpt-oss-20b", "gpt_oss", "<|channel|><|message|>", "harmony", "harmony"),
    ("Yunmo-Next-9B", "yunmo_next", "<|channel|><|message|>", "generic", "harmony"),
    ("gemma-4-e4b-it", "gemma4", "<|turn><|channel>", "gemma4", "gemma"),
    ("gemma-3-12b-it", "gemma3", "<start_of_turn>", "generic", "gemma"),
    ("DeepSeek-V3.1", "deepseek_v3", "<｜User｜><think>", "deepseek", "deepseek"),
    ("Qwen3.8-27B", "qwen3_5", "<|im_start|><think>", "qwen", "qwen"),
    ("Qwen4-35B-A3B", "qwen4_moe", "<|im_start|><think>", "qwen", "qwen"),
    ("Qwen2.5-3B-Instruct", "qwen2", "<|im_start|>", "qwen", "qwen"),
    ("Mistral-7B-Instruct-v0.3", "mistral", "[INST]", "mistral", None),
    ("Mixtral-8x7B", "mixtral", "[INST]", "mistral", None),
    ("Phi-4-mini", "phi3", "<|assistant|>", "phi", "phi"),
    ("c4ai-command-r", "cohere", "<|START_OF_TURN_TOKEN|>", "cohere", "cohere"),
    ("Llama-3.1-8B", "llama", "<|start_header_id|>", "llama", "llama"),
    ("InternVL3-8B", "internvl_chat", "<|im_start|>", "internvl", "internvl"),
    ("GLM-4.7", "glm4_moe", "<|observation|><think>", "glm", "glm"),
    ("GLM-OCR", "glm_ocr", "<|observation|>", "glm", "glm"),
    ("SmolLM3-3B", "smollm3", "<|im_start|><think>", "generic", "generic"),
]

# rows where today's choice is wrong, with why
WRONG = [
    # the template has its own system slot: merging the system prompt into the user turn discards it
    (
        "Mistral-Small-3.2-24B",
        "mistral3",
        "[SYSTEM_PROMPT][INST]",
        "mistral-system",
        None,
    ),
    # Magistral writes [THINK]; neither it nor Devstral has "mistral" in its name
    (
        "Magistral-Small",
        "mistral3",
        "[SYSTEM_PROMPT][INST][THINK]",
        "mistral-system",
        "mistral",
    ),
    # Gemma 1: the name matched the Gemma-4 adapter pattern
    ("gemma-7b-it", "gemma", "<start_of_turn>", "generic", "gemma"),
    # QwQ is a Qwen2 checkpoint with Qwen's one leading think block
    ("QwQ-32B", "qwen2", "<|im_start|><think>", "qwen", "qwen"),
    # a renamed directory
    ("my-finetune", "qwen3_5", "<|im_start|><think>", "qwen", "qwen"),
]


def _choose(tmp_path: Path, name: str, model_type: str, template: str):
    path = str(tmp_path / name)
    reasoning_parser.declare_reasoning_format(path, template, model_type)
    adapter = message_adapter.get_message_adapter(name, template, model_type)
    parser = reasoning_parser.get_reasoning_parser(path)
    return adapter.family_name(), parser.family_name()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(reasoning_parser, "_DECLARED", {})
    monkeypatch.setattr(reasoning_parser, "_BY_NAME", set())
    monkeypatch.setattr(message_adapter, "_BY_NAME", set())


def _by_name(name: str) -> tuple[str, str]:
    return (
        message_adapter.get_message_adapter(name).family_name(),
        reasoning_parser.get_reasoning_parser(name).family_name(),
    )


@pytest.mark.parametrize(
    "name,model_type,template,adapter,parser", FAMILIES, ids=[r[0] for r in FAMILIES]
)
def test_every_listed_family_keeps_its_choice(
    tmp_path, name, model_type, template, adapter, parser
) -> None:
    today = _by_name(name)
    got = _choose(tmp_path, name, model_type, template)
    # ``parser`` None: the declaration names none, so the name's choice stays
    assert got == (adapter, parser or today[1])
    assert got == today


@pytest.mark.parametrize(
    "name,model_type,template,adapter,parser", WRONG, ids=[r[0] for r in WRONG]
)
def test_the_declaration_replaces_a_wrong_name_choice(
    tmp_path, name, model_type, template, adapter, parser
) -> None:
    today = _by_name(name)
    got = _choose(tmp_path, name, model_type, template)
    assert got == (adapter, parser or today[1])
    assert got != today


def test_the_name_decides_only_when_nothing_is_declared_and_says_so_once(
    tmp_path, caplog
) -> None:
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            assert _choose(tmp_path, "my-mistral", "llama", "{{ x }}")[0] == "mistral"
    said = [r.getMessage() for r in caplog.records if "by its name" in r.getMessage()]
    assert sum("Message format" in m for m in said) == 1
    assert len(said) == 2  # one adapter line, one parser line


# a Mistral template with its own system slot: it raises on two turns of one role
_STRICT = (
    "{% set turns = messages[1:] if messages[0]['role'] == 'system' else messages %}"
    "{% if messages[0]['role'] == 'system' %}[SYSTEM_PROMPT]{{ messages[0]['content'] }}[/SYSTEM_PROMPT]{% endif %}"
    "{% for m in turns %}"
    "{% if (m['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('roles must alternate') }}{% endif %}"
    "{% if m['role'] == 'user' %}[INST]{{ m['content'] }}[/INST]{% else %}{{ m['content'] }}</s>{% endif %}"
    "{% endfor %}"
)


def _render(messages: list[dict]) -> str:
    def refuse(message: str) -> str:
        raise ValueError(message)

    env = jinja2.Environment()
    env.globals["raise_exception"] = refuse
    return env.from_string(_STRICT).render(messages=messages)


@pytest.mark.parametrize(
    "roles",
    [
        ("system", "user", "user"),
        ("system", "assistant", "user"),
        ("system", "system", "user"),
        ("system",),
        ("user", "user"),
    ],
    ids="-".join,
)
def test_a_system_slot_template_renders_every_turn_order(roles) -> None:
    messages = [{"role": r, "content": f"{r}-{i}"} for i, r in enumerate(roles)]
    adapted = message_adapter.adapt_messages(
        messages, "Mistral-Small-3.2", _STRICT, "mistral3"
    )
    out = _render(adapted)
    assert all(m["content"] in out for m in messages)
    if roles[0] == "system" and len(roles) > 1:
        assert out.startswith("[SYSTEM_PROMPT]system-0")
