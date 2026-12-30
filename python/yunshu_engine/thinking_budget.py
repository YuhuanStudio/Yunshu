from __future__ import annotations

"""Reasoning model thinking budget helpers.

The budget itself is enforced by one state machine, mlx-vlm's ``ThinkingBudgetCriteria``, with the template's own close form
(``make_forced_close_criteria``); the text-only processor that duplicated it had no caller and is deleted.

Also provides:
- Think-tag auto-detection: determines if a prompt enables reasoning mode
- Close pattern resolution: handles model-specific whitespace around </think/>
"""

import logging
import re

logger = logging.getLogger(__name__)

# The real Qwen3/Qwen3.5/DeepSeek-R1/GLM reasoning markers are <think> and
# </think> (NO slash). The slash form "<think/>" is a self-closing XML tag no model emits,
# so convert_tokens_to_ids("<think/>")→None / encode("</think/>")→multi-token garbage →
# detect_needs_think_prefix never pre-seeded _in_thinking on the streaming path and the WHOLE
# chain-of-thought leaked into delta.content.
THINK_START = "<think>"
THINK_END = "</think>"


def detect_needs_think_prefix(
    prompt_token_ids: list[int],
    tokenizer,
) -> bool:
    """Detect if prompt ends with an open <think/> tag (thinking enabled).

    Returns False for disabled-thinking patterns like <think/>\n</think/>
    where </think/> immediately follows <think/> in the prompt tail.

    Checks last few tokens for the think_start token,
    then verifies the think_end token doesn't follow immediately.
    """
    think_start_id = _get_think_token_id(tokenizer, "think_start_id")
    if think_start_id is None:
        try:
            think_start_id = tokenizer.convert_tokens_to_ids("<think>")  # no slash
            unk = getattr(tokenizer, "unk_token_id", None)
            if think_start_id == unk:
                return False
        except (AttributeError, KeyError, TypeError):
            return False

    if not think_start_id or not prompt_token_ids:
        return False

    last_tokens = list(prompt_token_ids[-3:])
    if think_start_id not in last_tokens:
        return False

    # <think/> found. Check if </think/> follows it (disabled thinking).
    last_idx = len(last_tokens) - 1 - last_tokens[::-1].index(think_start_id)
    after_start = last_tokens[last_idx + 1 :]

    if after_start:
        think_end_ids = _resolve_think_end_token_ids(tokenizer)
        if think_end_ids and think_end_ids[0] in after_start:
            return False

    return True


def resolve_think_close_pattern(
    tokenizer,
) -> tuple[list[int] | None, list[int] | None]:
    """Detect leading/trailing tokens around </think/> from the chat template.

    Different models use different patterns:
    - Qwen3/3.5, MiniMax: ``\\n</think/>\\n\\n``
    - DeepSeek V3.2, GLM-5: ``</think/>`` (no newlines)
    - GLM-4.6V: ``</think/>\\n``

    Returns (leading_token_ids, trailing_token_ids) or (None, None).

    Extracts whitespace patterns from the chat template
    surrounding the think_end tag.
    """
    think_end_str = getattr(tokenizer, "think_end", "</think>")  # no slash

    template_text = _get_chat_template_text(tokenizer)
    if not template_text:
        return None, None

    escaped = re.escape(think_end_str)
    pattern = re.compile(r"(\\n|\\r|[\n\r])*" + escaped + r"((?:\\n|\\r|[\n\r])*)")
    # The first mention is usually the history-parsing literal (``'</think>' in content``),
    # not the form the model was trained to emit (``'\n</think>\n\n'``): a bare forced close
    # after mid-sentence reasoning is not treated as a close by Qwen3.x (omlx 746447e2).
    # Prefer the first occurrence carrying any surrounding newline; templates whose close is
    # really bare (DeepSeek V3.2, GLM-5) have none and resolve to the first match as before.
    matches = list(pattern.finditer(template_text))
    if not matches:
        return None, None
    match = next((m for m in matches if m.group(0) != think_end_str), matches[0])

    raw_leading = (
        match.group(0).split(think_end_str)[0].replace("\\n", "\n").replace("\\r", "\r")
    )
    raw_trailing = (
        match.group(0).split(think_end_str)[1].replace("\\n", "\n").replace("\\r", "\r")
    )

    leading_ids = None
    trailing_ids = None
    if raw_leading:
        try:
            ids = tokenizer.encode(raw_leading, add_special_tokens=False)
            if ids:
                leading_ids = list(ids)
        except Exception:
            logger.debug("tokenizer encode for leading tags failed", exc_info=True)
    if raw_trailing:
        try:
            ids = tokenizer.encode(raw_trailing, add_special_tokens=False)
            if ids:
                trailing_ids = list(ids)
        except Exception:
            logger.debug("tokenizer encode for trailing tags failed", exc_info=True)

    return leading_ids, trailing_ids


def _get_think_token_id(tokenizer, attr_name: str) -> int | None:
    """Get a think-related token ID from tokenizer attributes or encode."""
    # Try common attribute names
    for name in (attr_name, "think_start_id", "think_start_token_id"):
        val = getattr(tokenizer, name, None)
        if val is not None and isinstance(val, int):
            return val

    # Try special tokens map
    special = getattr(tokenizer, "special_tokens_map", {}) or {}
    for key in ("think_start", "think"):
        token = special.get(key)
        if token:
            try:
                return tokenizer.convert_tokens_to_ids(token)
            except Exception:
                logger.debug("convert_tokens_to_ids failed", exc_info=True)

    return None


def _resolve_think_end_token_ids(tokenizer) -> list[int] | None:
    """Get token IDs for the think-end tag."""
    for name in ("think_end_id", "think_end_token_id"):
        val = getattr(tokenizer, name, None)
        if isinstance(val, int):
            return [val]
        elif isinstance(val, (list, tuple)):
            return list(val)

    try:
        return tokenizer.encode("</think>", add_special_tokens=False)  # no slash
    except Exception:
        logger.debug("tokenizer encode for </think> failed", exc_info=True)
        return None


def _get_chat_template_text(tokenizer) -> str | None:
    """Extract the chat template text from tokenizer."""
    # Try jinja template attribute
    for attr in ("chat_template", "default_chat_template"):
        tpl = getattr(tokenizer, attr, None)
        if tpl and isinstance(tpl, str):
            return tpl

    # Try tokenizer config
    if hasattr(tokenizer, "_tokenizer") and hasattr(
        tokenizer._tokenizer, "chat_template"
    ):
        ct = tokenizer._tokenizer.chat_template
        if isinstance(ct, dict):
            return ct.get("chat_template")
        return ct

    return None


def make_forced_close_criteria(tokenizer, processor, budget: int, **kwargs):
    """mlx-vlm ``ThinkingBudgetCriteria`` whose forced close is the template's own form.

    Upstream forces ``"\\n" + </think>`` and stops there; Qwen3.x renders
    ``\\n</think>\\n\\n`` and does not treat a close without its trailing newlines as the end
    of reasoning, so the answer is generated right after the template's trailing tokens.
    """
    from mlx_vlm.utils import ThinkingBudgetCriteria

    class _TemplateClose(ThinkingBudgetCriteria):
        _trailing: list[int] = []
        _trail_at: int | None = None

        def __call__(self, token_id: int):
            if self._trail_at is not None:
                if self._trail_at < len(self._trailing):
                    forced = self._trailing[self._trail_at]
                    self._trail_at += 1
                    self.forced_token_id = forced
                    return forced
                self._trail_at = None
                # upstream annotates int; None is its "nothing forced" value
                self.forced_token_id = None  # type: ignore[assignment]
                return None
            forcing = self.budget_exceeded
            out = super().__call__(token_id)
            if forcing and token_id == self.thinking_end_token_id and self._trailing:
                self._trail_at = 1
                self.forced_token_id = self._trailing[0]
                return self._trailing[0]
            return out

        def reset_thinking_state(self):
            super().reset_thinking_state()
            self._trail_at = None

    # A text-only load has no processor at all, so the engine's tokenizer is the one that owns the template.
    tok = getattr(processor, "tokenizer", None) or tokenizer
    if tok is None:
        raise ValueError(
            "a thinking budget needs a tokenizer: it reads the close the template writes from the "
            "tokenizer's chat template, and this load has neither a processor nor one of its own"
        )
    crit = _TemplateClose(tok, budget, **kwargs)
    try:
        leading, trailing = resolve_think_close_pattern(
            _TemplateSource(
                tokenizer, processor, kwargs.get("thinking_end_token", THINK_END)
            )
        )
    except Exception:
        logger.debug("think close pattern resolution failed", exc_info=True)
        return crit
    if leading or trailing:
        crit._forced_sequence = [*(leading or []), crit.thinking_end_token_id]
        crit._trailing = list(trailing or [])
    return crit


class _TemplateSource:
    """Tokenizer view that also finds the chat template on a processor."""

    def __init__(self, tokenizer, processor, think_end: str = THINK_END) -> None:
        self._tok = tokenizer
        self.chat_template = getattr(tokenizer, "chat_template", None) or getattr(
            processor, "chat_template", None
        )
        self.think_end = think_end

    def encode(self, text, add_special_tokens=False):
        return self._tok.encode(text, add_special_tokens=add_special_tokens)
