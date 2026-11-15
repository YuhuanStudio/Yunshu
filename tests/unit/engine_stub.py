"""Stand-ins for a loaded engine behind the real gateway routers (CPU only).

Every served model is a ``VLMEngine``: ``generate`` returns a dict and ``generate_stream`` yields
``RequestOutput`` items. A test replaces those two methods with fakes built from ``result`` and
``chunk``; ``loaded_engine`` is the engine they are attached to.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from yunshu_engine.request import RequestOutput
from yunshu_engine.vlm_engine import VLMEngine


def loaded_engine(model_name: str = "test-model", tokenizer: Any = None) -> VLMEngine:
    """A VLMEngine the gateway sees as loaded and running; no weights, no runner."""
    eng = VLMEngine(model_name)
    eng._model = object()
    eng._running = True
    eng._tokenizer = tokenizer
    # an adapter bank that knows every id: the routers pass the adapter id through
    eng._lora_manager = SimpleNamespace(is_registered=lambda _id: True)
    return eng


def unloaded_engine(model_name: str = "test-model") -> VLMEngine:
    """A VLMEngine that has not loaded a model."""
    return VLMEngine(model_name)


def result(
    text: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str | None = "stop",
    **extra: Any,
) -> dict:
    """What ``VLMEngine.generate`` returns."""
    return {
        "text": text,
        "finish_reason": finish_reason,
        "model": "stub",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": extra.pop("reasoning_tokens", 0),
        "cached_tokens": extra.pop("cached_tokens", 0),
        "logprobs": extra.pop("logprobs", None),
        "prompt_logprobs": extra.pop("prompt_logprobs", None),
        "stopped_by_stop_sequence": extra.pop("stopped_by_stop_sequence", False),
        **extra,
    }


def chunk(
    text: str = "",
    new_text: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finished: bool = False,
    finish_reason: str | None = None,
    **extra: Any,
) -> RequestOutput:
    """One item of ``VLMEngine.generate_stream``; ``text`` is the cumulative output."""
    return RequestOutput(
        request_id="stub",
        new_text=new_text,
        output_text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finished=finished,
        finish_reason=finish_reason,
        **extra,
    )
