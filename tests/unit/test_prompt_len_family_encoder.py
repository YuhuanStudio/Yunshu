"""prompt_len counts a template-less checkpoint's prompt with its family's encoder (arch registry)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import prompt_len  # noqa: E402


class _Tok:
    chat_template = None

    def __init__(self, path):
        self.name_or_path = str(path)

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def apply_chat_template(self, *a, **k):
        raise ValueError("no template")


def test_deepseek_v4_checkpoint_without_template_uses_the_registry_encoder(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))
    n = prompt_len.chat_tokens(_Tok(tmp_path), "hello")
    assert n > len("hello")


def test_unknown_family_still_raises_the_template_error(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "no_such_family"}))
    try:
        prompt_len.chat_tokens(_Tok(tmp_path), "hello")
    except ValueError as e:
        assert "no template" in str(e)
    else:
        raise AssertionError("expected the template error")


