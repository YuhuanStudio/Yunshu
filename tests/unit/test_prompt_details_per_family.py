"""Prompt details a family adapter must keep (B-079): gpt-oss reasoning between tool calls, MiniMax-M3's XML tool
format, and the NEWEST image for a model that reads one."""

from types import SimpleNamespace

from yunshu_engine import tool_format
from yunshu_engine.arch.generic.message_adapters import HarmonyMessageAdapter
from yunshu_engine.engine import Engine


def test_harmony_hands_the_reasoning_to_the_template_as_thinking():
    calls = [{"function": {"name": "f", "arguments": "{}"}}]
    out = HarmonyMessageAdapter().adapt(
        [
            {"role": "assistant", "content": "", "reasoning_content": "why",
             "tool_calls": calls},
            {"role": "assistant", "content": "said", "reasoning_content": "why",
             "tool_calls": calls},
            {"role": "assistant", "content": "answer", "reasoning_content": "why"},
        ]
    )  # fmt: skip
    assert out[0]["thinking"] == "why"
    assert "thinking" not in out[1]  # the template refuses both
    assert out[2]["thinking"] == "why"
    fields = object.__new__(Engine)._tool_fields({"thinking": "why"})
    assert fields == {"thinking": "why"}


def test_a_minimax_m3_template_is_not_read_as_hermes_json():
    template = "]<]minimax[>[<tool_call> arguments <mm:think>"
    found = tool_format.native_format(SimpleNamespace(chat_template=template))
    assert found is not None and found != tool_format.HERMES
    hermes = SimpleNamespace(chat_template="<tool_call>{arguments}</tool_call>")
    assert tool_format.native_format(hermes) == tool_format.HERMES


def test_a_one_image_model_gets_the_newest_image_in_its_own_turn():
    def image(url):
        return {"type": "image_url", "image_url": {"url": url}}

    messages = [
        {"role": "user", "content": [image("a"), {"type": "text", "text": "first"}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [image("b"), {"type": "text", "text": "second"}]},
    ]
    engine = object.__new__(Engine)
    engine._config = {"model_type": "glm_ocr"}
    out = engine._newest_image_only(messages)
    assert [p["type"] for p in out[0]["content"]] == ["text"]
    assert out[2] == messages[2] and len(messages[0]["content"]) == 2  # not mutated
    engine._config = {"model_type": "qwen3_vl"}
    assert engine._newest_image_only(messages) is messages


async def test_latest_image_pixels_and_placeholder_stay_in_the_same_turn():
    engine = object.__new__(Engine)
    engine._config = {"model_type": "glm_ocr"}
    engine._model_path = "glm_ocr"
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": "https://old.test/a"}],
        },
        {"role": "assistant", "content": "previous answer"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "read this"},
                {"type": "image_url", "image_url": "https://new.test/b"},
            ],
        },
    ]
    seen = []

    async def download(url):
        seen.append(url)
        return "/tmp/new-image"

    engine._download_image = download
    selected = engine._newest_image_only(messages)
    assert await engine._extract_images(selected) == ["/tmp/new-image"]
    assert seen == ["https://new.test/b"]
    rendered = engine._build_vlm_messages(selected, max_images=1)
    assert rendered[0]["content"] == ""
    assert rendered[-1]["content"] == [
        {"type": "text", "text": "read this"},
        {"type": "image"},
    ]
