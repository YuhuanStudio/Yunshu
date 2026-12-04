"""A scripted engine output with every field the output pipeline reads (a bare SimpleNamespace misses most of them)."""

from __future__ import annotations

from types import SimpleNamespace


def engine_out(new_text: str = "", finish_reason: str | None = None, **kw):
    fields = {
        "new_text": new_text,
        "finish_reason": finish_reason,
        "error": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "current_state": "normal",
        "logprobs": None,
        "matched_stop": None,
        "stopped_by_stop_sequence": False,
    }
    fields.update(kw)
    return SimpleNamespace(**fields)
