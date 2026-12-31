"""Read the request parsers through the real engine preparation, stopping before inference."""

from types import SimpleNamespace

import pytest

from yunshu_engine.engine import Engine
from yunshu_gateway.wire.parsers import anthropic, openai_chat, responses
from yunshu_gateway.wire.request import to_engine_kwargs

OFF = "{% if enable_thinking is defined and enable_thinking %}<think>{% else %}<think></think>{% endif %}"
ON = "{% if enable_thinking is undefined or enable_thinking %}<think>{% else %}<think></think>{% endif %}"


class PreparedError(Exception):
    pass


async def prepare(monkeypatch, template=OFF, family="qwen3_5", **kw):
    engine = Engine.__new__(Engine)
    engine._model = object()
    engine._config = {"model_type": family}
    engine._model_path = "review-model"
    engine._tokenizer = SimpleNamespace(chat_template=template)
    engine._processor = None
    engine._reasoning_markers_cache = (7, 8, "<think>", "</think>", False)

    async def media(*args):
        return []

    async def messages(items):
        return items

    got = {}

    async def stop(items, thinking, extra, **unused):
        got.update(thinking=thinking, extra=extra)
        raise PreparedError

    monkeypatch.setattr(engine, "_newest_image_only", lambda items: items)
    monkeypatch.setattr(engine, "_with_video_sound", messages)
    for name in ("_extract_images", "_extract_audio", "_resolve_videos"):
        monkeypatch.setattr(engine, name, media)
    monkeypatch.setattr(engine, "_check_request_supported", lambda *args: None)
    monkeypatch.setattr(engine, "_cleanup_temp_files", lambda *args: None)
    monkeypatch.setattr(engine, "_settle_rehearsal_early", stop)
    with pytest.raises(PreparedError):
        await anext(
            engine._generate_stream_impl(
                prompt=[{"role": "user", "content": "hi"}], **kw
            )
        )
    return got


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family",
    ["qwen3_5", "minicpmo5_5", "gemma4", "glm5_next", "deepseek_v4", "unknown"],
)
@pytest.mark.parametrize("template", [OFF, ON])
async def test_effort_enables_closed_switches_across_families(
    monkeypatch, family, template
):
    assert (await prepare(monkeypatch, template, family, reasoning_effort="high"))[
        "thinking"
    ] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client, effort",
    [(c, e) for c in ("sdk", "codex") for e in ("none", "minimal", "high")]
    + [("claude", "high")],
)
async def test_clients_reach_the_switch_with_their_own_thinking_contract(
    monkeypatch, client, effort
):
    if client == "sdk":
        req = openai_chat.ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={"reasoning_effort": effort},
        )
        core = openai_chat.parse(req)
    elif client == "codex":
        req = responses.ResponsesRequest(
            model="m", input="hi", reasoning={"effort": effort}
        )
        core = responses.parse(req, SimpleNamespace())
    else:
        # Claude Code's adaptive mode leaves the choice open; supported Anthropic efforts start at low.
        req = anthropic.AnthropicMessagesRequest(
            model="m",
            max_tokens=20,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
        )
        core = anthropic.parse(req, SimpleNamespace(), stop=None)
    assert (await prepare(monkeypatch, **to_engine_kwargs(core)))["thinking"] is (
        effort == "high"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kw, expected",
    [
        ({"enable_thinking": False, "reasoning_effort": "high"}, False),
        ({"reasoning_effort": "high", "json_schema": {"type": "object"}}, False),
        (
            {
                "reasoning_effort": "high",
                "chat_template_kwargs": {"yunshu_answer_now": True},
            },
            False,
        ),
        (
            {
                "reasoning_effort": "high",
                "tools": [
                    {"type": "function", "function": {"name": "f", "parameters": {}}}
                ],
            },
            True,
        ),
        (
            {
                "reasoning_effort": "high",
                "tools": [
                    {"type": "function", "function": {"name": "f", "parameters": {}}}
                ],
                "tool_choice": "required",
            },
            True,
        ),
    ],
)
async def test_constraints_tools_and_explicit_choices(monkeypatch, kw, expected):
    assert (await prepare(monkeypatch, **kw))["thinking"] is expected


@pytest.mark.asyncio
async def test_effort_ladders_and_plain_templates_keep_their_contract(monkeypatch):
    ladder = OFF + "{% set reasoning_effort = reasoning_effort|default('low') %}"
    got = await prepare(monkeypatch, ladder, reasoning_effort="high")
    assert got["thinking"] is False and got["extra"]["reasoning_effort"] == "high"
    got = await prepare(monkeypatch, "{{ messages }}", reasoning_effort="high")
    assert got["thinking"] is None
