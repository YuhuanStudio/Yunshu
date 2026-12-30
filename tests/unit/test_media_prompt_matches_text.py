"""A prompt with media is the text prompt plus placeholders (R2 M1).

The media path used to rebuild every message as ``{role, content}``: one image anywhere in a conversation removed
every tool call, tool-call id, tool name and reasoning part from the prompt. For generated conversations and every
chat template available (the committed fixtures, the Qwen4 chat encoder, and the templates of the model
directories present on this machine), removing the placeholders from the media render must give the text render.
"""

from __future__ import annotations

import glob
import json
import random
import re
from pathlib import Path
from typing import Any

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from yunshu_engine.arch.qwen4 import qwen4_chat
from yunshu_engine.engine import Engine

FIXTURES = Path(__file__).parents[1] / "fixtures" / "chat_templates"
# Inkling 2 writes each medium as a turn of its own; Nemotron puts a newline after <image>, numbers two or more
PLACEHOLDER = re.compile(
    r"<\|message_(?:user|tool)\|>(?:read_file)?<\|content_image\|><\|unused_\d+\|><\|end_message\|>"
    r"| *<image \d+>[ \n]*"
    r"|\(<image>\./</image>\)"  # MiniCPM-o writes its picture this way
    r"|<image>(?:\n(?!</tool_response>))?|<\|?[^<>\s]*(?:image|img|audio|video|vision)[^<>\s]*\|?>",
    re.IGNORECASE,
)


class _Tok:
    """A tokenizer that renders one jinja chat template as transformers does."""

    bos_token = "<s>"

    def __init__(self, template: str) -> None:
        self.chat_template = template

    def apply_chat_template(self, messages, tokenize=False, tools=None, **kw):
        kw.pop("num_audios", None)
        texts, _ = render_jinja_template(
            conversations=[messages],
            tools=tools,
            chat_template=self.chat_template,
            bos_token=self.bos_token,
            eos_token="</s>",
            **kw,
        )
        return texts[0]


def _qwen4_tok() -> Any:
    tok: Any = _Tok("")
    qwen4_chat.install(tok)
    render = tok._chat_template
    tok.apply_chat_template = lambda messages, tokenize=False, **kw: render(
        messages, **kw
    )
    return tok


def _templates() -> dict[str, Any]:
    out: dict[str, Any] = {
        f.stem: json.loads(f.read_text())["chat_template"]
        for f in sorted(FIXTURES.glob("*.json"))
    }
    for root in ("/Volumes/P5Plus/models", "/Volumes/Micron/models"):
        for depth in ("*", "*/*"):
            # some keep the template in a JSON file of their own (SmolVLM, Idefics)
            for f in sorted(glob.glob(f"{root}/{depth}/chat_template.json")):
                out[str(Path(f).parent)] = json.loads(Path(f).read_text())[
                    "chat_template"
                ]
            for f in sorted(glob.glob(f"{root}/{depth}/chat_template.jinja")):
                out[str(Path(f).parent)] = Path(f).read_text()
    out["qwen4_encoder"] = None
    return out


TEMPLATES = _templates()


def _same_but_pictures(media: str, text: str) -> bool:
    """Whether ``media`` is ``text`` with placeholders put in. Spacing is the template's own where a picture stands
    (MiniCPM writes each part on its own line, SmolVLM drops the space after "User:" before a picture) and exact
    everywhere else."""
    pieces = re.split(rf"\s*(?:{PLACEHOLDER.pattern})\s*", media, flags=re.IGNORECASE)
    return bool(re.fullmatch(r"\s*".join(map(re.escape, pieces)), text))


# text models among the fixtures: nothing to compare. Named, so a template that stops rendering fails the test below
TEXT_ONLY = {"qwen2_5"}


def _engine(tok: Any) -> Engine:
    engine = Engine("/models/test")
    engine._tokenizer = tok
    # mlx-vlm processors render with the same template; what they are handed is what matters
    engine._processor = tok
    return engine


def _media(rng: random.Random) -> list[dict]:
    return [{"type": "image_url", "image_url": {"url": "file:///x.png"}}] * rng.choice(
        (1, 1, 2)
    )


def _content(rng: random.Random, text: str, image: bool):
    """``text`` alone, or with images in front or behind (between text runs is a separate test)."""
    if not image:
        return text
    part = {"type": "text", "text": text}
    return [*_media(rng), part] if rng.random() < 0.5 else [part, *_media(rng)]


def _conversation(seed: int) -> list[dict]:
    rng = random.Random(seed)
    messages: list[dict] = [{"role": "system", "content": "You are an agent."}]
    for turn in range(rng.randint(1, 3)):
        messages.append(
            {
                "role": "user",
                "content": _content(
                    rng, f"question {turn}", turn == 0 or rng.random() < 0.3
                ),
            }
        )
        for step in range(rng.randint(0, 2)):
            ids = [f"call_{turn}_{step}_{i}" for i in range(rng.randint(1, 2))]
            args = {"path": f"/f{turn}", "limit": rng.randint(1, 9), "deep": {"a": [1]}}
            assistant: dict = {
                "role": "assistant",
                "content": rng.choice(("", "Let me look.")),
                "tool_calls": [
                    {
                        "id": i,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps(args),
                        },
                    }
                    for i in ids
                ],
            }
            if rng.random() < 0.7:
                assistant["reasoning_content"] = f"I need file {turn}-{step}."
            messages.append(assistant)
            for i in ids:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": i,
                        "name": "read_file",
                        "content": _content(rng, f"result of {i}", rng.random() < 0.3),
                    }
                )
        messages.append(
            {
                "role": "assistant",
                "content": f"answer {turn}",
                "reasoning_content": f"Done with {turn}.",
            }
        )
    messages.append({"role": "user", "content": "and now?"})
    if rng.random() < 0.2:
        messages.append({"role": "assistant", "content": "The answer is"})
    return messages


# stands for a user turn that holds pictures alone, which the text render would leave out altogether
_PICTURE = "\u00a7"


def _as_media_turns(engine: Any, messages: list[dict]) -> list[dict]:
    """The turns the media render writes: where the template puts a tool result's picture outside the result, it
    follows in a user turn (B-490)."""
    # as the media render has them: every picture part is of the kind "image"
    named = [
        {
            **m,
            "content": [
                {"type": "image"} if p["type"] != "text" else p for p in m["content"]
            ],
        }
        if isinstance(m["content"], list)
        else m
        for m in messages
    ]
    out = engine._tool_media_to_user_turn(named)
    if out is named:
        return messages
    before = {id(m) for m in named}
    return [
        {**m, "content": [{"type": "text", "text": _PICTURE}, *m["content"]]}
        if id(m) not in before and m["role"] == "user"
        else m
        for m in out
    ]


def _places_images(tok: Any) -> bool:
    try:
        text = tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "x"}, {"type": "image"}],
                }
            ],
            add_generation_prompt=True,
        )
    except Exception:  # noqa: BLE001
        return False
    return bool(PLACEHOLDER.search(text))


def _tok_of(name: str) -> Any:
    template = TEMPLATES[name]
    return _qwen4_tok() if template is None else _Tok(template)


def test_the_templates_without_an_image_placeholder_are_the_known_ones():
    fixtures = {n for n in TEMPLATES if not n.startswith("/")}
    assert {n for n in fixtures if not _places_images(_tok_of(n))} == TEXT_ONLY


@pytest.mark.parametrize(
    "name",
    sorted(
        n
        for n in set(TEMPLATES) - TEXT_ONLY
        if not n.startswith("/") or _places_images(_tok_of(n))
    ),
)
def test_media_render_is_the_text_render_plus_placeholders(name):
    tok = _tok_of(name)
    checked = 0
    for seed in range(40):
        messages = _conversation(seed)
        engine = _engine(tok)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        extra = {"tools": tools} if seed % 2 else None
        thinking = (None, True, False)[seed % 3]
        try:
            # where the template writes a tool result's picture outside the result, the picture follows it in a user
            # turn (B-490): the text render to compare with is that of the same turns
            text = engine._format_prompt(
                _as_media_turns(engine, messages),
                enable_thinking=thinking,
                template_extra=extra,
            )
        except ValueError:
            continue  # a conversation this template does not accept at all
        media = engine._apply_vlm_template_with_cache(
            messages, enable_thinking=thinking, template_extra=extra
        )
        assert PLACEHOLDER.search(media), seed
        expected = PLACEHOLDER.sub("", text).replace(_PICTURE, "")
        assert _same_but_pictures(media, expected), (seed, media, expected)
        checked += 1
    assert checked >= 10, checked


@pytest.mark.parametrize(
    "name",
    sorted(
        n
        for n in set(TEMPLATES) - TEXT_ONLY
        if not n.startswith("/") or _places_images(_tok_of(n))
    ),
)
def test_text_picture_text_is_the_template_over_the_parts_as_sent(name):
    tok = _tok_of(name)
    render = tok.apply_chat_template
    asked: list[dict] = []

    def record(messages, **kw):
        asked.append(kw)
        return render(messages, **kw)

    tok.apply_chat_template = record
    media = _engine(tok)._apply_vlm_template_with_cache(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look "},
                    {"type": "image_url", "image_url": {"url": "file:///x.png"}},
                    {"type": "text", "text": "closely"},
                    {"type": "text", "text": "now"},
                ],
            }
        ]
    )
    kw = asked[-1]
    parts = [
        {"type": "text", "text": "look "},
        {"type": "image"},
        {"type": "text", "text": "closely"},
        {"type": "text", "text": "now"},
    ]
    assert media == render([{"role": "user", "content": parts}], **kw)


def test_only_the_spacing_where_a_picture_stands_is_the_templates_own():
    assert _same_but_pictures("Q\n<image><end>", "Q<end>")
    assert _same_but_pictures("<image>\n<image>\nQ<end>", "Q<end>")
    assert _same_but_pictures("User:<image>Q", "User: Q")
    assert not _same_but_pictures("Q\n<image><end>\n", "Q<end>")
    assert not _same_but_pictures("<image>Q<end>", "Q<tool_call><end>")


def test_tool_history_reasoning_and_ids_reach_the_media_messages():
    engine = _engine(_Tok(TEMPLATES["qwen3_8"]))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "file:///x.png"}},
                {"type": "text", "text": "closely"},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "thinking",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"n": 3}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "ok"},
    ]
    user, assistant, tool = engine._build_vlm_messages(
        engine._prepare_template_messages(messages)
    )
    assert user["content"] == [
        {"type": "text", "text": "look"},
        {"type": "image"},
        {"type": "text", "text": "closely"},
    ]
    assert assistant["content"] == ""
    assert assistant["reasoning_content"] == "thinking"
    assert assistant["tool_calls"][0]["function"]["arguments"] == {"n": 3}
    assert (tool["tool_call_id"], tool["name"], tool["content"]) == ("c1", "f", "ok")
    # a token count prepares the same way, so a template that iterates the arguments renders it
    prepared = engine._prepare_template_messages(messages)
    assert prepared[1]["tool_calls"][0]["function"]["arguments"] == {"n": 3}


def test_the_template_cache_gives_one_clips_render_to_no_other():
    """Two clips of the same length reach the template as the same number of frames and the same placeholder, so
    only when each frame was tells them apart. That rides in the template cache key, and the prompt it renders
    carries it, so the served prefix cache sees it too (SPEC-144 round 2 item 1)."""
    from yunshu_engine.video_input import FrameGroup

    engine = _engine(_Tok(TEMPLATES["qwen3_8"]))
    engine._config["model_type"] = "qwen3_vl"  # the family that says "<2.0 seconds>"
    messages = [
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": "file:///x.mp4"}}],
        }
    ]

    def render(times: tuple[float, ...]) -> str:
        return engine._apply_vlm_template_with_cache(
            messages,
            frame_groups=[FrameGroup(count=2, times=times, paths=("f1", "f2"))],
        )

    first = render((0.0, 2.0))
    assert "<0.0 seconds>" in first and "<2.0 seconds>" in first, first
    assert render((0.0, 2.0)) == first, "the same clip again is its own render"
    other = render((1.5, 3.5))
    assert other != first, "another clip of the same length renders differently"
    assert "<1.5 seconds>" in other and len(other) == len(first)
