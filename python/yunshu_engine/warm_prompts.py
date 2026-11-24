# Upstream (inspired): waybarrios/vllm-mlx (Apache-2.0) vllm_mlx/prompt_warmup.py @ 2b931cfe
"""Startup warm prompts: ``YUNSHU_WARM_PROMPTS`` resolved to texts (the engine prefills them into the prefix cache)."""

from __future__ import annotations

import logging
import os

from . import settings

logger = logging.getLogger(__name__)


def resolve_warm_prompts() -> list[str]:
    """Resolve YUNSHU_WARM_PROMPTS (||-separated text or file paths).

    Supports:
    - Inline text: "prompt1||prompt2||prompt3"
    - File paths: "/path/to/prompts.txt" or "~/prompts.txt"
    - Mixed: "inline text||/path/to/file.txt||more text"

    Returns:
        List of resolved prompt strings.
    """
    raw = (settings.get("YUNSHU_WARM_PROMPTS") or "").strip()
    if not raw:
        return []

    prompts: list[str] = []
    for part in raw.split("||"):
        text = part.strip()
        if not text:
            continue
        # If it looks like a file path, try reading it
        if text.startswith("/") or text.startswith("~"):
            try:
                expanded = os.path.expanduser(text)
                with open(expanded) as f:
                    file_text = f.read().strip()
                if file_text:
                    prompts.append(file_text)
                else:
                    logger.debug(f"Warm prompt file empty: {text}")
            except Exception:
                logger.debug(f"Warm prompt file not found: {text}", exc_info=True)
        else:
            prompts.append(text)

    return prompts
