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


def note_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return "" if content is None else str(content)


def _append_note(message: dict, block: str) -> dict:
    """``message`` with ``block`` at the end of its content; media parts survive.

    A trailing text part takes the block itself, so a turn that the client sent as one text
    block renders the same bytes as the same turn sent as a string.
    """
    content = message.get("content")
    if isinstance(content, list):
        last = content[-1] if content else None
        if isinstance(last, dict) and last.get("type") == "text":
            text = last.get("text", "")
            joined = f"{text}\n\n{block}" if text else block
            return dict(message, content=[*content[:-1], dict(last, text=joined)])
        return dict(message, content=[*content, {"type": "text", "text": block}])
    return dict(message, content=f"{content}\n\n{block}" if content else block)


def place_instructions(messages: list[dict]) -> list[dict]:
    """The one rule for instruction (``system`` / ``developer``) messages, on every route.

    The leading run becomes the single system message. Where a later run goes depends on what it follows:

    - a user turn: appended to that turn in a ``<system-reminder>`` block, so the prompt before it is unchanged;
    - an assistant turn: a ``[System note]`` user turn of its own;
    - the results of a tool call, before the next assistant turn or the end: a ``[System note]`` user turn there
      (omlx 5a0a15a7);
    - any other place around tool calls (between a call and its results, between parallel results, or before a
      user turn that follows results): the system message. It costs one full prefill per new note, and it is used
      because the served model obeyed a note appended inside a tool result far less often.

    Token counters are dropped. Applying the function twice changes nothing.
    """
    systems: list[dict] = []
    turns: list[dict] = []
    pending: list[dict] = []

    def flush(following: dict | None) -> None:
        if not pending:
            return
        before = turns[-1] if turns else {}
        role = before.get("role")
        after = following.get("role") if following else None
        in_call = before.get("tool_calls") and after == "tool"
        if (role == "tool" and after not in (None, "assistant")) or in_call:
            systems.extend(dict(m, role="system") for m in pending)
        else:
            text = "\n\n".join(t for m in pending if (t := note_text(m.get("content"))))
            if not text:
                pass
            elif role == "user":
                turns[-1] = _append_note(
                    before, f"<system-reminder>\n{text}\n</system-reminder>"
                )
            else:
                turns.append(
                    {
                        "role": "user",
                        "content": f"[System note]\n{text}\n[/System note]",
                    }
                )
        pending.clear()

    for m in messages:
        if not _is_instruction(m):
            flush(m)
            turns.append(dict(m))
            continue
        kept = strip_token_counter(m)
        if kept is None or is_token_counter_message(kept):
            continue
        if not turns:
            systems.append(dict(kept, role="system"))
        else:
            pending.append(kept)
    flush(None)
    return _merge_leading_system(systems) + turns


class GenericMessageAdapter(MessageAdapter):
    """Generic: pass-through with minimal cleanup."""

    def adapt(self, messages: list[dict]) -> list[dict]:
        return place_instructions(messages)

    def family_name(self) -> str:
        return "generic"


# ── Registry & Auto-Detection ────────────────────────────────────────────────


_BY_NAME: set[str] = set()


def get_message_adapter(
    model_name: str | None = None, template: str = "", model_type: str = ""
) -> MessageAdapter:
    """Get the appropriate message adapter for a model.

    The family the checkpoint declares (chat template, ``model_type``); the model name only when it declares none;
    else the generic pass-through.
    """
    from yunshu_engine.arch.generic import message_adapters as families

    family = families.declared_family(template, model_type)
    if family is None and model_name:
        for pattern, hinted in families._MODEL_FAMILY_HINTS:
            if pattern.search(model_name):
                family = hinted
                if model_name not in _BY_NAME:
                    _BY_NAME.add(model_name)
                    logger.info(
                        "Message format of %s by its name: %s", model_name, family
                    )
                break
    return families._REGISTRY.get(family or "generic", GenericMessageAdapter)()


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


def adapt_messages(
    messages: list[dict],
    model_name: str | None = None,
    template: str = "",
    model_type: str = "",
) -> list[dict]:
    """Convenience: adapt messages for a model in one call."""
    adapter = get_message_adapter(model_name, template, model_type)
    return adapter.adapt(order_tool_results(place_instructions(messages)))


def register_message_adapter(family: str, adapter_cls: type[MessageAdapter]) -> None:
    from yunshu_engine.arch.generic import message_adapters as families

    families._REGISTRY[family] = adapter_cls
