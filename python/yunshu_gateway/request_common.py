"""Request-model behaviour every protocol shares: null means unset, no logits processors over HTTP, the effective
max-token rule. A mixin of pydantic validators; each request model keeps its own fields.

A protocol that folds more at the same step (OpenAI's ``allowed_tools``) overrides ``_after_clean``.
"""

from __future__ import annotations

from typing import Any, Literal, cast

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator


class RequestCommon(BaseModel):
    # Set by the server on a request it makes itself (a compaction summary): the turn renders as the conversation's own
    # turns do (tools included, so the prefix cache holds it) and answers in text, opened with this.
    _answer_only: str = PrivateAttr(default="")

    # Extra samplers, named as llama.cpp's server names them; ``None`` = off / the engine default (the arithmetic
    # is yunshu_engine/sampler_math.py). Every protocol that inherits this takes them as top-level fields.
    typical_p: float | None = Field(
        default=None, gt=0.0, le=1.0
    )  # locally typical sampling; 1 = off
    mirostat: Literal[0, 2] | None = (
        None  # 2 = mirostat v2 (v1 is not offered); replaces top-k/top-p/min-p
    )
    mirostat_tau: float | None = Field(
        default=None, gt=0.0, le=100.0
    )  # target surprise, default 5.0
    mirostat_eta: float | None = Field(
        default=None, gt=0.0, le=10.0
    )  # learning rate, default 0.1
    dry_multiplier: float | None = Field(default=None, ge=0.0, le=100.0)  # 0 = DRY off
    dry_base: float | None = Field(default=None, ge=1.0, le=16.0)  # default 1.75
    dry_allowed_length: int | None = Field(default=None, ge=1, le=4096)  # default 2
    dry_sequence_breakers: list[str] | None = Field(
        default=None, max_length=64
    )  # default \n : " *
    # subtracted from lower-case English word tokens inside Chinese prose; None = YUNSHU_CHINESE_ENGLISH_PENALTY
    chinese_english_penalty: float | None = Field(default=None, ge=0.0, le=100.0)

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
        return cast(int, mct if mct is not None else self.max_tokens)  # type: ignore[attr-defined]


def answer_only_extra(req, thinking: bool | None) -> dict:
    """The engine passthrough of ``_answer_only``. ``thinking``: the mode this request's conversation renders in
    (None: the engine default), which the prefix keeps: a Messages request without ``thinking`` renders it off."""
    opening = getattr(req, "_answer_only", "")
    if not opening:
        return {}
    flag: dict = {"prefill": opening}
    if thinking is not None:
        flag["prefix_thinking"] = thinking
    return {"chat_template_kwargs": {"yunshu_answer_now": flag}}
