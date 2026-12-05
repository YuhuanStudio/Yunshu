"""A tokenizer stand-in built from a committed template fixture (tests/fixtures/chat_templates/<name>.json): the chat template
rendered by Transformers' own jinja environment, the added / special tokens and the optional ``response_template``. No weights, no
vocab file: enough for everything ``yunshu_engine.chat_profile`` reads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "chat_templates"


class FixtureTokenizer:
    def __init__(self, name: str):
        d = json.loads((FIXTURES / f"{name}.json").read_text())
        self.name = name
        self.chat_template = d["chat_template"]
        self.response_template = d["response_template"]
        self._added = d["added_tokens"]
        self.all_special_tokens = d["special"]
        self.eos_token = d["eos"]

    def get_added_vocab(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self._added)}

    def apply_chat_template(
        self, messages: list[dict], tokenize: bool = False, **kwargs: Any
    ) -> str:
        from transformers.utils.chat_template_utils import render_jinja_template

        out = render_jinja_template(
            [messages],
            chat_template=self.chat_template,
            bos_token="",
            eos_token=self.eos_token or "",
            **kwargs,
        )
        out = out[0] if isinstance(out, tuple) else out
        return out[0] if isinstance(out, list) else out


def names() -> list[str]:
    return sorted(p.stem for p in FIXTURES.glob("*.json"))
