from __future__ import annotations

"""Message format adapters for model-specific chat template input.

Some model families require special message formatting
before applying the chat template. These adapters transform the standard
OpenAI-style message list into the format expected by each model family.

Adapters are auto-detected from model name and applied in _apply_chat_template().
"""

import logging
import re
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class MessageAdapter(ABC):
    @abstractmethod
    def adapt(self, messages: list[dict]) -> list[dict]:
        """Transform messages for this model family."""
        ...

    @abstractmethod
    def family_name(self) -> str: ...


def _has_media(content) -> bool:
    return isinstance(content, list) and any(
        isinstance(p, dict) and p.get("type") not in (None, "text") for p in content
    )


def _as_parts(content) -> list:
    if isinstance(content, list):
        return list(content)
    return [{"type": "text", "text": content}] if content else []


def _prepend_text(content, text: str):
    """``text`` ahead of ``content``; list content (media parts) stays a list."""
    if isinstance(content, list):
        return [{"type": "text", "text": text}, *content]
    return f"{text}\n\n{content}" if content else text


def _join_content(a, b):
    """Two same-role turns merged; media parts survive."""
    if isinstance(a, list) or isinstance(b, list):
        return _as_parts(a) + _as_parts(b)
    return f"{a}\n{b}"


def _merge_leading_system(messages: list[dict]) -> list[dict]:
    """Merge a run of consecutive leading ``system`` messages into one.

    Templates such as Qwen's accept a system message only as ``messages[0]`` ("System message
    must be at the beginning"), so ``instructions`` plus the ``developer`` messages Codex sends
    (both become ``system``) must reach the template as a single one.
    """
    n = 0
    while n < len(messages) and messages[n].get("role") == "system":
        n += 1
    if n < 2:
        return messages

    def text(c) -> str:
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return "\n".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in c
            )
        return "" if c is None else str(c)

    merged = "\n\n".join(t for t in (text(m.get("content")) for m in messages[:n]) if t)
    return [{"role": "system", "content": merged}, *messages[n:]]


_TOKEN_COUNTER = re.compile(r"\s*<total_tokens>[^<]*</total_tokens>\s*")


def is_token_counter_message(message: dict) -> bool:
    """Claude Code appends a lone ``<total_tokens>N tokens left</total_tokens>`` system
    message whose number changes every turn. It carries no instruction; keeping it
    anywhere in the prompt invalidates the cached prefix on every turn."""
    if message.get("role") not in ("system", "developer"):
        return False
    content = message.get("content")
    if isinstance(content, list):
        if len(content) != 1 or not isinstance(content[0], dict):
            return False
        content = content[0].get("text")
    return isinstance(content, str) and _TOKEN_COUNTER.fullmatch(content) is not None


_TOKEN_COUNTER_SUFFIX = re.compile(
    r"\n{0,2}<total_tokens>\d+ tokens left</total_tokens>"
)


def strip_token_counter(message: dict) -> dict | None:
    """The instruction message without Claude Code's ``<total_tokens>`` budget markers (omlx 38f420d9).

    Besides the lone marker message, Claude Code appends the marker (with a freshly decremented number) to
    the end of the system text, or as an extra system block, so a prompt that carries it diverges at that
    point on every request and nothing after it is reused. The marker is informational. ``None`` when the
    message holds nothing else; the same message object when it holds no marker.
    """
    content = message.get("content")
    if isinstance(content, str):
        if "<total_tokens>" not in content:
            return message
        stripped = _TOKEN_COUNTER_SUFFIX.sub("", content)
        return dict(message, content=stripped) if stripped.strip() else None
    if isinstance(content, list):
        kept = []
        for part in content:
            block = part.get("text") if isinstance(part, dict) else None
            if isinstance(block, str) and "<total_tokens>" in block:
                block = _TOKEN_COUNTER_SUFFIX.sub("", block)
                if not block.strip():
                    continue
                part = dict(part, text=block)
            kept.append(part)
        if len(kept) == len(content) and all(
            a is b for a, b in zip(kept, content, strict=True)
        ):
            return message
        return dict(message, content=kept) if kept else None
    return message


def _is_instruction(message: dict) -> bool:
    return message.get("role") in ("system", "developer")


def _note_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return "" if content is None else str(content)


def post_tool_note_indexes(messages: list[dict]) -> set[int]:
    """Indexes of instruction messages that sit in a run right after a tool result and
    before the next assistant turn (or the end). Those stay in place as user notes
    (omlx 5a0a15a7); every other instruction message is hoisted. Token counters never
    count (they are dropped)."""
    out: set[int] = set()
    prev_role: str | None = None
    i, n = 0, len(messages)
    while i < n:
        if not _is_instruction(messages[i]):
            prev_role = messages[i].get("role")
            i += 1
            continue
        j = i
        while j < n and _is_instruction(messages[j]):
            j += 1
        if prev_role == "tool" and (j >= n or messages[j].get("role") == "assistant"):
            out.update(
                k for k in range(i, j) if not is_token_counter_message(messages[k])
            )
        i = j
    return out


def _hoist_system(messages: list[dict]) -> list[dict]:
    """Canonical instruction block for templates that only accept it first.

    Exception (omlx 5a0a15a7): a system/developer note that arrives right after a tool
    result and before the next assistant turn (or at the end) stays in place as its own
    ``[System note]`` user turn. Claude Code sends hook/reminder notes there every turn;
    hoisting them into the leading block rewrites the front of the prompt and re-prefills
    the whole conversation each time. A note between a tool call and its results, or
    between two tool results, is still hoisted (a user turn there breaks tool pairing).
    """
    notes = post_tool_note_indexes(messages)
    systems: list[dict] = []
    turns: list[dict] = []
    pending: list[str] = []

    def flush() -> None:
        if pending:
            note = "[System note]\n" + "\n\n".join(pending) + "\n[/System note]"
            turns.append({"role": "user", "content": note})
            pending.clear()

    for idx, m in enumerate(messages):
        if not _is_instruction(m):
            flush()
            turns.append(dict(m))
        else:
            kept = strip_token_counter(m)
            if kept is None or is_token_counter_message(kept):
                continue
            if idx in notes:
                text = _note_text(kept.get("content"))
                if text:
                    pending.append(text)
            else:
                systems.append(dict(kept, role="system"))
    flush()
    return _merge_leading_system(systems) + turns


class GenericMessageAdapter(MessageAdapter):
    """Generic: pass-through with minimal cleanup."""

    def adapt(self, messages: list[dict]) -> list[dict]:
        return _hoist_system(messages)

    def family_name(self) -> str:
        return "generic"


# ── Registry & Auto-Detection ────────────────────────────────────────────────


def get_message_adapter(model_name: str | None = None) -> MessageAdapter:
    """Get the appropriate message adapter for a model.

    Auto-detects based on model name, falls back to generic pass-through.
    """
    if model_name:
        from yunshu_engine.arch.generic import message_adapters as families

        for pattern, family in families._MODEL_FAMILY_HINTS:
            if pattern.search(model_name):
                adapter_cls = families._REGISTRY.get(family, GenericMessageAdapter)
                return adapter_cls()
    return GenericMessageAdapter()


def keeps_mid_conversation_system(model_name: str | None = None) -> bool:
    """No adapter lowers instruction messages to user turns for prefix reuse.

    The gateway hoists instruction content before rendering system-first templates.
    """
    return False


def order_tool_results(messages: list[dict]) -> list[dict]:
    """Each run of ``tool`` messages in the preceding assistant's ``tool_calls`` order.

    Qwen's chat templates (and most others) render tool results as ordered
    ``<tool_response>`` blocks and never read ``tool_call_id``, so parallel results a client
    returns in completion order were paired with the wrong calls. Results whose id matches no
    call keep their relative order after the matched ones (stable sort). Adopted from oMLX
    57440b05d (Anthropic route only there); here every route's template input.
    """
    out: list[dict] = []
    order: dict = {}
    run: list[dict] = []

    def flush() -> None:
        if len(run) > 1 and order:
            run.sort(key=lambda m: order.get(m.get("tool_call_id") or "", len(order)))
        out.extend(run)
        run.clear()

    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "tool":
            run.append(msg)
            continue
        flush()
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            order = {
                c.get("id"): i
                for i, c in enumerate(msg.get("tool_calls") or [])
                if isinstance(c, dict) and c.get("id")
            }
        out.append(msg)
    flush()
    return out


def adapt_messages(messages: list[dict], model_name: str | None = None) -> list[dict]:
    """Convenience: adapt messages for a model in one call."""
    adapter = get_message_adapter(model_name)
    return adapter.adapt(order_tool_results(_hoist_system(messages)))


def register_message_adapter(family: str, adapter_cls: type[MessageAdapter]) -> None:
    from yunshu_engine.arch.generic import message_adapters as families

    families._REGISTRY[family] = adapter_cls
