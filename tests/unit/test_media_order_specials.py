"""The order of the message is the order of the prompt; special tokens are the template's (SPEC-177).

The media path converts a request's parts to template parts in message order, renders them through the
model's own chat template, and tokenizes the result. Two rules hold that path together:

1. A medium stays where the message put it: the shared conversion hands the template the parts in the
   order the message arranged them, so audio (or a picture) before the text reaches the template before
   the text, and the reverse reaches it after. A template that cannot express the order — nemotron's
   always writes its audio marker before the text — collapses the two arrangements; that is the
   template's limit, named in the order table, not the engine's.
2. Special tokens are the template's: a family whose chat template writes its own markers is tokenized
   without extras, because the rendered prompt already carries them. The stock mlx-vlm ownership set
   decides; measured on every family with a checkpoint on disk, add_special_tokens True and False give
   the same ids, so the rule changes no family's prompt.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from yunshu_engine.engine import Engine

PROMPT = "Describe exactly what you see / hear."
FIXTURES = Path(__file__).parents[1] / "fixtures" / "chat_templates"

AUDIO_OAI: dict = {
    "type": "input_audio",
    "input_audio": {"data": "DUMMY", "format": "wav"},
}
IMAGE_OAI: dict = {"type": "image_url", "image_url": {"url": "file:///x.png"}}
TEXT: dict = {"type": "text", "text": PROMPT}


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


def _engine(tok: Any = None) -> Engine:
    engine = Engine("/models/test")
    if tok is not None:
        engine._tokenizer = tok
        engine._processor = tok
    return engine


def _part_order(content: list[dict]) -> list[str]:
    """The part types the shared conversion hands the template for one user turn, in order."""
    for m in _engine()._build_vlm_messages([{"role": "user", "content": content}]):
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            return [p["type"] for p in m["content"]]
    return []


def test_media_parts_stay_in_the_order_of_the_message():
    # a medium before the text reaches the template before the text …
    assert _part_order([AUDIO_OAI, TEXT]) == ["audio", "text"]
    assert _part_order([IMAGE_OAI, TEXT]) == ["image", "text"]
    # … and after it where the message put it after (the reordering SPEC-158 reported)
    assert _part_order([TEXT, AUDIO_OAI]) == ["text", "audio"]
    assert _part_order([TEXT, IMAGE_OAI]) == ["text", "image"]
    # interleaved media and text keep every boundary
    assert _part_order([AUDIO_OAI, TEXT, IMAGE_OAI, TEXT]) == [
        "audio",
        "text",
        "image",
        "text",
    ]
    # repeated media keep their count and place
    assert _part_order([AUDIO_OAI, AUDIO_OAI, TEXT]) == ["audio", "audio", "text"]


def test_audio_marker_renders_where_the_message_puts_it():
    # end to end on a family whose template can express the order: gemma4 writes <|audio|> where the
    # part stands, so the marker moves with the message. (nemotron's template cannot — it always writes
    # <so_embedding> before the text — a template limit the order table names, not an engine one.)
    tok = _Tok(json.loads((FIXTURES / "gemma4.json").read_text())["chat_template"])
    engine = _engine(tok)

    def render(content: list[dict]) -> str:
        return engine._apply_vlm_template_with_cache(
            [{"role": "user", "content": content}], enable_thinking=False, num_audios=1
        )

    first, last = render([AUDIO_OAI, TEXT]), render([TEXT, AUDIO_OAI])
    assert first.index("<|audio|>") < first.index(PROMPT)
    assert last.index("<|audio|>") > last.index(PROMPT)


def _model(model_type: str | None) -> Any:
    config = (
        SimpleNamespace(model_type=model_type)
        if model_type is not None
        else SimpleNamespace()
    )
    return SimpleNamespace(config=config)


class _Proc:
    def __init__(
        self,
        chat_template: str | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> None:
        if chat_template is not None:
            self.chat_template = chat_template
        if tokenizer_chat_template is not None:
            self.tokenizer = SimpleNamespace(chat_template=tokenizer_chat_template)


@pytest.mark.parametrize(
    "model_type", ["gemma3", "gemma3n", "gemma4", "gemma4_unified", "laguna"]
)
def test_template_owning_families_are_tokenized_without_extras(model_type: str):
    from yunshu_engine.batch_runner import _special_tokens_for

    assert _special_tokens_for(_model(model_type), _Proc(chat_template="x")) is False


def test_a_template_owning_family_without_a_template_keeps_the_specials():
    from yunshu_engine.batch_runner import _special_tokens_for

    # no chat template anywhere: nothing owns the markers, so tokenization adds them
    assert _special_tokens_for(_model("gemma4"), _Proc()) is True
    # the template lives on the tokenizer, where the processors keep it
    assert (
        _special_tokens_for(_model("gemma4"), _Proc(tokenizer_chat_template="x"))
        is False
    )


def test_other_families_keep_the_stock_special_tokens():
    from yunshu_engine.batch_runner import _special_tokens_for

    assert _special_tokens_for(_model("qwen3_5"), _Proc(chat_template="x")) is True
    assert _special_tokens_for(_model(None), _Proc(chat_template="x")) is True


def test_no_media_tokenize_site_hardcodes_special_tokens():
    import yunshu_engine.batch_runner as br

    # source-scan: four call sites deep in media preparation, each needing a real processor to run
    src = Path(br.__file__).read_text()
    assert "add_special_tokens=True" not in src
