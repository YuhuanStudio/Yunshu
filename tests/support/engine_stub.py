"""Stand-ins for a loaded engine behind the real gateway routers (CPU only).

Every served model is an ``Engine``: ``generate`` returns a dict and ``generate_stream`` yields
``RequestOutput`` items. A test replaces those two methods with fakes built from ``result`` and
``chunk``; ``loaded_engine`` is the engine they are attached to.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from yunshu_engine.engine import Engine
from yunshu_engine.request import RequestOutput


def loaded_engine(model_name: str = "test-model", tokenizer: Any = None) -> Engine:
    """An Engine the gateway sees as loaded and running; no weights, no runner."""
    eng = Engine(model_name)
    eng._model = object()
    eng._running = True
    eng._tokenizer = tokenizer
    # an adapter bank that knows every id: the routers pass the adapter id through
    eng._lora_manager = SimpleNamespace(is_registered=lambda _id: True)
    # the gateway folds ``generate_stream`` for every non-stream body: a test that fakes ``generate``
    # alone gets the stream of that fake's result (reasoning markup split into reasoning-state outputs)
    eng.generate_stream = stream_of_generate(eng)  # type: ignore[method-assign]
    return eng


def stream_of_generate(eng: Engine):
    import re

    async def stream(**kwargs: Any):
        res = await eng.generate(**kwargs)
        text = res.get("text") or ""
        parts: list[tuple[str, str]] = []
        m = re.match(r"\s*<think>(.*?)</think>(.*)\Z", text, re.S)
        if m:
            parts = [("reasoning", m.group(1)), ("normal", m.group(2))]
        elif text:
            parts = [("normal", text)]
        base = dict(
            prompt_tokens=res.get("prompt_tokens", 0),
            reasoning_tokens=res.get("reasoning_tokens", 0),
            cached_tokens=res.get("cached_tokens", 0),
        )
        lps = list(res.get("logprobs") or [])
        for i, (state, piece) in enumerate(parts):
            yield RequestOutput(
                request_id="stub",
                new_text=piece,
                current_state=state,
                completion_tokens=0,
                logprobs=lps if i == 0 and lps else None,
                prompt_logprobs=res.get("prompt_logprobs") if i == 0 else None,
                **base,
            )
        finish = res.get("finish_reason")
        yield RequestOutput(
            request_id="stub",
            finished=True,
            finish_reason=finish,
            completion_tokens=res.get("completion_tokens", 0),
            stopped_by_stop_sequence=bool(res.get("stopped_by_stop_sequence")),
            matched_stop=res.get("matched_stop"),
            logprobs=lps if not parts and lps else None,
            prompt_logprobs=res.get("prompt_logprobs") if not parts else None,
            **base,
        )

    return stream


def unloaded_engine(model_name: str = "test-model") -> Engine:
    """An Engine that has not loaded a model."""
    return Engine(model_name)


def result(
    text: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str | None = "stop",
    **extra: Any,
) -> dict:
    """What ``Engine.generate`` returns."""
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
    """One item of ``Engine.generate_stream``; ``text`` is the cumulative output."""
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
