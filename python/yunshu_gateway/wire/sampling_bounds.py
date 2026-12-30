"""The bounds a sampling value has to stay inside, asked in one place.

Every HTTP dialect declares them on its request model, so pydantic refuses a value the sampler could
not use and the caller gets a 400 naming the field. MCP ``generate`` and a realtime ``session.update``
read a bare object instead: there is no model in the way, so they ask the same model the same question
through here. One declaration, one message, every dialect — a range added to the request model is a
range every dialect honours.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class SamplingRefusedError(Exception):
    """A sampling value the sampler cannot use. ``field`` is spelled the way the request spells it."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


def check(sampling: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``sampling`` as the request model reads it and raise :class:`SamplingRefusedError` on the
    first value that is impossible.

    The values come back as the model reads them, so a dialect that folds one gets the same fold the
    HTTP dialects get (a ``top_k`` of -1 is the vLLM / llama.cpp spelling of "disabled" and becomes 0).
    Keys the model does not declare, and ``None``, are not this function's to judge: a dialect drops
    what it does not define and says nothing about it.
    """
    from pydantic import ValidationError

    from .parsers.openai_chat import ChatCompletionRequest

    declared = ChatCompletionRequest.model_fields
    given = {k: v for k, v in sampling.items() if v is not None and k in declared}
    try:
        model = ChatCompletionRequest.model_validate(
            {"model": "s", "messages": [{"role": "user", "content": "x"}], **given}
        )
    except ValidationError as exc:
        for err in exc.errors():
            where = err["loc"]
            if where and where[0] in given:
                raise SamplingRefusedError(str(where[0]), str(err["msg"])) from None
        raise SamplingRefusedError(
            next(iter(given), "sampling"), str(exc.errors()[0]["msg"])
        ) from None
    return {k: getattr(model, k) for k in given}
