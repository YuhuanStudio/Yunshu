# Upstream (inspired): vllm-project/vllm (Apache-2.0) tests/reasoning/test_gemma4_reasoning_parser.py @ 68088ed
from __future__ import annotations

"""Reasoning output parser factory.

Auto-detects and parses reasoning/thinking output from different model
families. Each parser handles the specific format used by a model family
to separate reasoning from the final answer.

Supported families:
- Qwen3/3.5: <think/>...</think/> tags
- DeepSeek-R1: <think/>...</think/> with \n patterns
- GLM-4/5: <think/>...</think/> with specific whitespace
- Harmony/gpt_oss: [REASONING]...[/REASONING] markers
- Gemma4: <start_think/>...</end_think/> tags
- Generic: fallback <think/>...</think/> parser

All parsers now:
- Use finditer/search instead of match() to handle leading whitespace
- Handle multiple think/unthink cycles (concatenating reasoning)
- Estimate reasoning_tokens via len//4 heuristic (character count ≈ 4× token count)
"""

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .chat_profile import ChatProfile

logger = logging.getLogger(__name__)


# A JSON object / array payload (a tool call, structured output). Tag text inside it
# (``"use </think> tags"``) is data, never a reasoning boundary.
_STRUCTURED_START = re.compile(r'^\s*(\{|\[\s*(\{|\[|"|\]|-?\d|true\b|false\b|null\b))')


def _looks_structured(text: str) -> bool:
    return _STRUCTURED_START.match(text) is not None


@dataclass
class ReasoningOutput:
    content: str
    reasoning: str | None = None
    reasoning_tokens: int = 0


class ReasoningParser(ABC):
    """Base class with shared extraction logic.

    Subclasses define _OPEN_RE and _CLOSE_RE for their tag format.
    The parse() method handles multiple think/unthink cycles and
    leading content before the first tag.
    """

    _OPEN_RE: re.Pattern  # opening tag pattern
    _CLOSE_RE: re.Pattern  # closing tag pattern
    # Named tag formats have ONE leading think block (as in vLLM's streaming
    # parsers): once the leading block closed, later tags are answer text
    # (code quoting the tags), not reasoning boundaries, and the residual-tag
    # strip does not apply (omlx 6e7b5854/70317133).
    LEADING_BLOCK_ONLY = True

    @abstractmethod
    def family_name(self) -> str: ...

    def parse(self, text: str, *, prompt_opens_think: bool = False) -> ReasoningOutput:
        """Extract reasoning from text, handling multiple cycles.

        Handles:
        - Leading content before first think tag
        - Multiple think/unthink cycles (reasoning concatenated)
        - Unclosed think tags (rest treated as reasoning)
        - LEADING_BLOCK_ONLY families: only the first block is reasoning;
          everything after it (quoted tags included) is content verbatim
        """
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        pos = 0

        # CLOSING-ONLY case: Qwen3/Qwen3.5/DeepSeek-R1 chat templates inject the
        # opening <think> themselves, so the MODEL output frequently contains only
        # the closing </think> (no opening tag). Treat everything up to that first
        # close as reasoning (the open was templated). Without this the whole CoT +
        # the literal </think> leaked into content and reasoning_tokens was 0 — the
        # NORMAL thinking-mode wire format for the most common reasoning models.
        _first_open = self._OPEN_RE.search(text)
        _first_close = self._CLOSE_RE.search(text)
        if prompt_opens_think and (
            _first_open is None or text[: _first_open.start()].strip()
        ):
            # The prompt, rather than the generated text, supplied the opening.
            # A length/EOS cut before any close is still entirely reasoning.
            if _first_close is None:
                thought = text.strip()
                return ReasoningOutput(
                    content="",
                    reasoning=thought or None,
                    reasoning_tokens=max(1, len(thought) // 4) if thought else 0,
                )
            reasoning_parts.append(text[: _first_close.start()].strip())
            pos = _first_close.end()
        if (
            _first_close
            and not reasoning_parts
            and not _looks_structured(text)
            and (_first_open is None or _first_close.start() < _first_open.start())
        ):
            reasoning_parts.append(text[: _first_close.start()].strip())
            pos = _first_close.end()

        for m in self._OPEN_RE.finditer(text):
            # Skip matches inside already-processed regions
            if m.start() < pos:
                continue
            if _looks_structured(text[pos:]):
                break  # the rest is a JSON payload: its tag text is data
            if self.LEADING_BLOCK_ONLY and (
                reasoning_parts or text[pos : m.start()].strip()
            ):
                # One leading block per turn (Qwen3.x/Qwen4, omlx 70317133):
                # everything after the first block — quoted tags included —
                # is answer text, not another reasoning cycle.
                break
            # Everything before this open tag is content
            content_parts.append(text[pos : m.start()])
            think_start = m.end()
            # Find the matching close tag
            close_m = self._CLOSE_RE.search(text, think_start)
            if close_m:
                reasoning_parts.append(text[think_start : close_m.start()].strip())
                pos = close_m.end()
            else:
                # Unclosed tag — rest is reasoning
                reasoning_parts.append(text[think_start:].strip())
                pos = len(text)
                break

        # Any remaining text after the last close tag is content
        if pos < len(text):
            content_parts.append(text[pos:])

        if reasoning_parts:
            reasoning = "\n".join(r for r in reasoning_parts if r)
            # Strip any residual think tags from content. In the closing-only
            # case (templated <think>), a SECOND unmatched </think> emitted inside the
            # answer (e.g. "r1</think>mid</think>tail") was dumped to content verbatim —
            # the leftover </think> leaked as visible text. Remove the format's own
            # open/close markers from the final content (they are parse artifacts here).
            content = "".join(content_parts)
            if _looks_structured(content) or self.LEADING_BLOCK_ONLY:
                # leading-block families keep quoted tags verbatim: they are
                # answer text, not parse artifacts to strip (omlx 70317133)
                content = content.strip()
            else:
                content = self._CLOSE_RE.sub("", self._OPEN_RE.sub("", content)).strip()
            return ReasoningOutput(
                content=content,
                reasoning=reasoning,
                reasoning_tokens=max(1, len(reasoning) // 4) if reasoning else 0,
            )
        return ReasoningOutput(content=text.strip())


# ── Tag patterns ──────────────────────────────────────────────────────────────

# ``\s*(?:/\s*)?`` matches what ``\s*/?\s*`` does but has one way to split a whitespace run: the adjacent
# ``\s*`` pair made a long run after ``<think`` without a ``>`` cost O(run^2) (16K spaces: 0.4 s).
_THINK_OPEN = re.compile(r"<think\s*(?:/\s*)?>", re.DOTALL)
_THINK_CLOSE = re.compile(r"</think\s*(?:/\s*)?>", re.DOTALL)
_REASONING_OPEN = re.compile(r"\[REASONING\]", re.DOTALL | re.IGNORECASE)
_REASONING_CLOSE = re.compile(r"\[/REASONING\]", re.DOTALL | re.IGNORECASE)
_START_THINK_OPEN = re.compile(r"<start_think\s*(?:/\s*)?>", re.DOTALL)
_END_THINK_CLOSE = re.compile(r"</end_think\s*(?:/\s*)?>", re.DOTALL)
_BRACKET_THINK_OPEN = re.compile(r"\[THINK\]", re.DOTALL)
_BRACKET_THINK_CLOSE = re.compile(r"\[/THINK\]", re.DOTALL)


TOOL_CALL_MARKER = "<tool_call>"


def close_reasoning_at_tool_call(text: str, prompt_opens_think: bool) -> str:
    """Qwen3.5-family models sometimes write ``<tool_call>`` before closing ``</think>``.
    The call marker is the implicit end of reasoning (vLLM Qwen3ReasoningParser, SGLang
    Qwen3 detector): insert the missing ``</think>`` so the parser delivers the call as
    content instead of reasoning text. Only call this when the request declared tools."""
    idx = text.find(TOOL_CALL_MARKER)
    if idx < 0:
        return text
    head = text[:idx]
    depth = (
        int(prompt_opens_think)
        + len(_THINK_OPEN.findall(head))
        - len(_THINK_CLOSE.findall(head))
    )
    if depth <= 0:
        return text
    return head + "</think>" + text[idx:]


def close_unterminated_reasoning(
    text: str, prompt_opens_think: bool, constrained: bool = False
) -> str:
    """A reply that ends (EOS, stop, length) inside the reasoning block the PROMPT opened has no
    ``</think>``: all of it is reasoning, not content (the VLM path and the streaming split
    already agree). Append the missing close so the parser reports it as reasoning. Text that
    carries any close tag, or that is a structured payload, is returned unchanged. A
    ``constrained`` request (json_schema / regex / choice / grammar) never reasons: its first
    token is already the answer (``positive``, ``42``, ``"abc"``), so it is returned unchanged."""
    if constrained or not prompt_opens_think or not text or not text.strip():
        return text
    if _THINK_CLOSE.search(text) or _THINK_OPEN.search(text) or _looks_structured(text):
        return text
    return text + "</think>"


def tool_call_marker_id(tokenizer) -> int | None:
    """Token id of ``<tool_call>`` when the tokenizer has it as one token, else None."""
    try:
        ids = tokenizer.encode(TOOL_CALL_MARKER, add_special_tokens=False)
    except Exception:
        return None
    return int(ids[0]) if len(ids) == 1 else None


# ── Parser subclasses ────────────────────────────────────────────────────────


class GenericReasoningParser(ReasoningParser):
    """Generic fallback: <think/>...</think/> tags."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE
    # Preserve the legacy multi-cycle contract for undeclared, unknown formats.
    LEADING_BLOCK_ONLY = False

    def family_name(self) -> str:
        return "generic"


class CheckpointReasoningParser(ReasoningParser):
    """Literal reasoning markers / message kinds declared by the loaded tokenizer.

    Covers checkpoints whose markers have no named parser (including namespaced
    think tags and response_template frames). The normal family parsers keep their
    existing whitespace and legacy-marker semantics.
    """

    LEADING_BLOCK_ONLY = True

    def __init__(self, profile: ChatProfile):
        assert profile.reasoning_open and profile.reasoning_close
        self._OPEN_RE = re.compile(re.escape(profile.reasoning_open))
        self._CLOSE_RE = re.compile(re.escape(profile.reasoning_close))
        self._frame = profile.frame
        # Framed protocols may carry several reasoning messages in one turn.
        self.LEADING_BLOCK_ONLY = profile.frame is None
        self._kinds = {
            token: field
            for field, tokens in (profile.frame.kinds.items() if profile.frame else ())
            for token in tokens
        }
        header = (
            rf"(?:{re.escape(profile.frame.header)}[^<]*)?"
            if profile.frame and profile.frame.header
            else ""
        )
        self._field_re = re.compile(
            header + "(" + "|".join(re.escape(t) for t in self._kinds) + ")"
        )

    def family_name(self) -> str:
        return "checkpoint"

    def parse(self, text: str, *, prompt_opens_think: bool = False) -> ReasoningOutput:
        frame = self._frame
        if frame is None or not self._kinds or not frame.close:
            return super().parse(text, prompt_opens_think=prompt_opens_think)
        if prompt_opens_think:
            # The prompt may stop just after the reasoning kind token.
            assert self._frame is not None
            opening = next(
                t for t, field in self._kinds.items() if field == "reasoning_content"
            )
            text = opening + text
        reasoning: list[str] = []
        content: list[str] = []
        pos = 0
        while pos < len(text):
            match = self._field_re.match(text, pos)
            if match is None:
                rest = text[pos:]
                # A stop inside a frame header has no body to expose.
                if not frame.header or not (
                    frame.header.startswith(rest) or rest.startswith(frame.header)
                ):
                    content.append(rest)
                break
            end = text.find(frame.close, match.end())
            body = text[match.end() : end if end >= 0 else len(text)]
            next_pos = end + len(frame.close) if end >= 0 else len(text)
            field = self._kinds[match.group(1)]
            if field == "reasoning_content":
                reasoning.append(body.strip())
            elif field == "tool_calls":
                # The tool parser needs its recipient and kind marker intact.
                content.append(text[pos:next_pos])
            else:
                content.append(body)
            pos = next_pos
        thought = "\n".join(r for r in reasoning if r)
        return ReasoningOutput(
            content="".join(content).strip(),
            reasoning=thought or None,
            reasoning_tokens=max(1, len(thought) // 4) if thought else 0,
        )


# ── Registry & Auto-Detection ────────────────────────────────────────────────


# model path -> the family its checkpoint declares (``declare_reasoning_format``, at load); the
# gateway asks by model id and has no tokenizer
_DECLARED: dict[str, str] = {}
_CHECKPOINT: dict[str, ReasoningParser] = {}
_BY_NAME: set[str] = set()


def declare_reasoning_format(
    model_path: str,
    template: str,
    model_type: str,
    *,
    profile: ChatProfile | None = None,
) -> None:
    """Record what the checkpoint declares, for every later ``get_reasoning_parser`` of this model."""
    from yunshu_engine.arch.generic import reasoning_parsers as families

    family = families.declared_family(template, model_type)
    if family is None:
        _DECLARED.pop(model_path, None)
    else:
        _DECLARED[model_path] = family
    _CHECKPOINT.pop(model_path, None)
    if profile and profile.reasoning_open and profile.reasoning_close:
        parser = families._REGISTRY.get(family or "", GenericReasoningParser)
        if not (
            parser._OPEN_RE.fullmatch(profile.reasoning_open)
            and parser._CLOSE_RE.fullmatch(profile.reasoning_close)
        ):
            _CHECKPOINT[model_path] = CheckpointReasoningParser(profile)


def get_reasoning_parser(model_name: str | None = None) -> ReasoningParser:
    """Get the appropriate reasoning parser for a model.

    The family the loaded checkpoint declares; the model name only when it declares none; else generic.
    """
    from yunshu_engine.arch.generic import reasoning_parsers as families

    if model_name is not None and model_name in _CHECKPOINT:
        return _CHECKPOINT[model_name]
    family = _detect_family(model_name) if model_name else "generic"
    parser_cls = families._REGISTRY.get(family, GenericReasoningParser)
    return parser_cls()


def _detect_family(model_name: str) -> str:
    from yunshu_engine.arch.generic import reasoning_parsers as families

    declared = _DECLARED.get(model_name)
    if declared is not None:
        return declared
    for pattern, family in families._MODEL_FAMILY_HINTS:
        if pattern.search(model_name):
            if model_name not in _BY_NAME:
                _BY_NAME.add(model_name)
                logger.info(
                    "Reasoning format of %s by its name: %s", model_name, family
                )
            return family
    return "generic"
