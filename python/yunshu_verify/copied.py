"""CPU-only copied-run accounting; never substitute token counts or token strings for IDs."""

from __future__ import annotations

import statistics
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

unknown = "not known"
approximate = "approximate (retokenized)"


@lru_cache(maxsize=8)
def local_tokenizer(model: str):
    """Read only a local tokenizer.json, never model weights or a network resource."""
    from tokenizers import Tokenizer

    path = Path(model)
    if not (path / "tokenizer.json").is_file():
        from .session import catalog_entry, model_dirs, resolve_model_dir
        from .sources.models import load_catalog

        try:
            try:
                entry = catalog_entry(model)
            except KeyError:
                matches = [
                    r for r in load_catalog() if Path(r.get("dir", "")).name == model
                ]
                if len(matches) != 1:
                    return None
                entry = matches[0]
            path = resolve_model_dir(entry, model_dirs())
        except (KeyError, FileNotFoundError, OSError):
            return None
    # a checkpoint may bring a tiktoken file only (Qwen4), and `tokenizers` answers a missing or unreadable file with a
    # bare Exception: the share of copied tokens is a label beside a speed, never a reason to end the run
    if not (path / "tokenizer.json").is_file():
        return None
    try:
        return Tokenizer.from_file(str(path / "tokenizer.json"))
    except Exception:  # noqa: BLE001
        return None


def measure(
    prompt: str | None,
    reply: str | None,
    *,
    prompt_ids: list[int] | None = None,
    reply_ids: list[int] | None = None,
    model: str = "",
    tokenizer: Any = None,
) -> dict:
    """Prefer captured IDs, otherwise label local retokenization explicitly.

    Retokenized text excludes the chat template and can merge token boundaries differently;
    even an exact reply with a retokenized prompt is labelled approximate.
    """
    source = "exact IDs"
    if prompt_ids is None or reply_ids is None:
        tokenizer = (
            tokenizer
            if tokenizer is not None
            else local_tokenizer(model)
            if model
            else None
        )
        if (
            tokenizer is None
            or (prompt_ids is None and prompt is None)
            or (reply_ids is None and reply is None)
        ):
            return {"copied": unknown, "copied_source": unknown}

        def encode(text):
            ids = tokenizer.encode(text, add_special_tokens=False)
            return ids.ids if hasattr(ids, "ids") else list(ids)

        if prompt_ids is None:
            prompt_ids = encode(prompt)
        if reply_ids is None:
            reply_ids = encode(reply)
        source = approximate
    share = copied_share(prompt_ids, reply_ids)
    return {
        "copied": share if share is not None else unknown,
        "copied_source": source if share is not None else unknown,
    }


def aggregate(rows: list[dict]) -> dict:
    """One median per prompt, with unknowns propagated instead of silently discarded."""
    vals = [r.get("copied") for r in rows]
    if not vals or not all(isinstance(v, (float, int)) for v in vals):
        return {"copied": unknown, "copied_source": unknown}
    return {
        "copied": statistics.median(cast("list[float]", vals)),
        "copied_source": "exact IDs"
        if all(r.get("copied_source") == "exact IDs" for r in rows)
        else approximate,
    }


def display(row: dict) -> str:
    value = row.get("copied")
    if not isinstance(value, (int, float)):
        return unknown
    return f"{value:.1%} ({row.get('copied_source', unknown)})"


def copied_share(
    prompt_ids: list[int] | None, reply_ids: list[int] | None
) -> float | None:
    """Fraction covered by matching eight-token windows from the prompt or prior reply.

    Earlier reply windows must finish before the matched window starts. Overlapping
    matches count each reply token once. Missing IDs or an empty reply are unknown.
    """
    if prompt_ids is None or not reply_ids:
        return None
    width = 8
    seen = {
        tuple(prompt_ids[i : i + width]) for i in range(len(prompt_ids) - width + 1)
    }
    covered = [False] * len(reply_ids)
    for i in range(len(reply_ids) - width + 1):
        prior = i - width
        if prior >= 0:
            seen.add(tuple(reply_ids[prior : prior + width]))
        if tuple(reply_ids[i : i + width]) in seen:
            covered[i : i + width] = [True] * width
    return sum(covered) / len(reply_ids)
