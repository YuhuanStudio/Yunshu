"""Shared helpers of test_assistant_prefill.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from yunshu_engine.engine import Engine


class _RecordingTokenizer:
    """Records the kwargs apply_chat_template was called with, and emulates a real
    template: continue_final_message keeps the assistant turn open (no end token)."""

    def __init__(self):
        self.last_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_kwargs = kwargs
        out = []
        for m in messages:
            out.append(f"<|{m['role']}|>{m.get('content', '')}")
        if kwargs.get("add_generation_prompt"):
            out.append("<|assistant|>")  # fresh empty turn opened
        elif kwargs.get("continue_final_message"):
            pass  # turn stays open — last assistant content is the live continuation point
        return "".join(out)


def _engine(tok):
    eng = Engine.__new__(Engine)
    eng._tokenizer = tok
    eng._model_name = "test-model"
    return eng
