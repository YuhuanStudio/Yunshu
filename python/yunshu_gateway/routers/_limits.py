"""Shared request-schema checks for the non-LLM routers (audio, images, embeddings, scoring).

Each helper raises ``ValueError`` with the field-prefixed message the model validators always used,
so a pydantic validator turns it into the same 422 body.
"""

from __future__ import annotations

from collections.abc import Sequence


def require_text(field: str, value: str | None) -> None:
    """The field must be a non-blank string."""
    if not value or not value.strip():
        raise ValueError(f"{field}: field is required and cannot be empty")


def reject_overlong(field: str, texts: Sequence[object], max_chars: int) -> None:
    """No string in ``texts`` may exceed ``max_chars`` characters."""
    for i, t in enumerate(texts):
        if isinstance(t, str) and len(t) > max_chars:
            raise ValueError(
                f"{field}: item at index {i} exceeds {max_chars} characters "
                f"({len(t)}). Split or truncate the input."
            )
