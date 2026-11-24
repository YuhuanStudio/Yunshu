"""Request-model behaviour every protocol shares: null means unset, no logits processors over HTTP, the effective
max-token rule. A mixin of pydantic validators; each request model keeps its own fields.

A protocol that folds more at the same step (OpenAI's ``allowed_tools``) overrides ``_after_clean``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, field_validator, model_validator


class RequestCommon(BaseModel):
    @field_validator("logits_processors", check_fields=False)
    @classmethod
    def _no_http_logits_processors(cls, v):
        if v:
            raise ValueError(
                "cannot be sent over HTTP: processors are Python callables; omit it or send []"
            )
        return v

    @classmethod
    def _after_clean(cls, data: Any) -> Any:
        return data

    @model_validator(mode="before")
    @classmethod
    def _null_means_unset(cls, data):
        from .schemas.nulls import clean_request

        return cls._after_clean(clean_request(cls, data))

    def effective_max_tokens(self) -> int:
        """max_completion_tokens if set, else max_tokens (OpenAI SDK compat)."""
        mct = getattr(self, "max_completion_tokens", None)
        return mct if mct is not None else self.max_tokens  # type: ignore[attr-defined]
