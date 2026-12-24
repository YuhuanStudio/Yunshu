"""Native-omni prompt building for the realtime socket."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from fastapi import HTTPException

from yunshu_engine import settings

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)


def _omni_realtime_enabled(registry: EngineRegistry) -> bool:
    """Native-omni on the realtime socket. On by default whenever a speakable model
    is available — the served model has a Talker (reused, no second copy), or
    YUNSHU_OMNI_MODEL points at a dedicated one. ``YUNSHU_REALTIME_OMNI=off`` forces
    the ASR→LLM→TTS cascade; ``=on`` forces native on. A non-omni model has no Talker,
    so this is False for it → cascade, unchanged."""
    flag = settings.get("YUNSHU_REALTIME_OMNI")
    if flag in ("0", "false", "no", "off"):
        return False
    if flag in ("1", "true", "yes", "on"):
        return True
    if settings.get("YUNSHU_OMNI_MODEL"):
        return True
    try:
        from ..routers.omni import _shared_speakable_model

        return _shared_speakable_model(registry) is not None
    except Exception:  # noqa: BLE001 - no engine yet → cascade
        return False


# Cached native-omni speech capability. None = not yet probed.
_OMNI_SPEECH_READY: bool | None = None


def _omni_speech_ready(registry: EngineRegistry) -> bool:
    """True iff the configured omni model is actually loadable AND has a Talker.

    ``_omni_realtime_enabled()`` only checks the env flags; the configured
    ``YUNSHU_OMNI_MODEL`` may be a non-omni model (no Talker) or fail to load. In
    that case the realtime path must fall back to the ASR→LLM→TTS cascade rather
    than erroring — so ``YUNSHU_REALTIME_OMNI=1`` is safe to leave on with any
    model. A probe of a model is cached process-wide; "nothing is loaded" is not. ``load()`` runs on the calling thread (the same context the
    omni stream path already loads in) and is a cached no-op once the boot-time
    preload has run; in the no-Talker fallback it loads once, then caches False."""
    global _OMNI_SPEECH_READY
    if _OMNI_SPEECH_READY is not None:
        return _OMNI_SPEECH_READY
    try:
        from ..routers.omni import _get_omni_engine

        eng = _get_omni_engine(registry)
        eng.load()  # idempotent; raises ValueError if the model has no Talker
        _OMNI_SPEECH_READY = getattr(eng, "model", None) is not None
    except HTTPException:
        return (
            False  # nothing loaded that speaks, yet: a model loaded later must be found
        )
    except Exception as e:
        logger.warning(
            "Native-omni speech unavailable (%s) — realtime will use the "
            "ASR→LLM→TTS cascade instead of native speech-to-speech.",
            e,
        )
        _OMNI_SPEECH_READY = False
    return _OMNI_SPEECH_READY


def _omni_realtime_active(registry: EngineRegistry) -> bool:
    """The single predicate the realtime request paths branch on: env opted-in
    AND a Talker model is actually loadable. When env-enabled but the model can't
    speak, this is False and the path gracefully uses the ASR→LLM→TTS cascade.
    ``_omni_realtime_enabled()`` is checked first so the (cheap) env gate
    short-circuits before the (one-time, heavier) load probe."""
    return _omni_realtime_enabled(registry) and _omni_speech_ready(registry)


# Bound multi-turn omni context so the Thinker's prefill (and thus TTFT, the one
# latency axis that matters for the flagship) stays low even in long conversations.
_OMNI_HISTORY_MAX_CHARS = 1500


# Default voice persona — used only when the request carries no system message.
# Voice wants SHORT, spoken-style replies: a long monologue is poor voice UX, and on
# native omni the Talker can't outpace playback for long replies anyway, so a concise
# reply keeps the round-trip snappy. A user/Yunmo system message overrides this
# entirely; YUNSHU_OMNI_PERSONA overrides the default text (set it empty to disable).
_OMNI_DEFAULT_PERSONA = (
    "You are a warm, natural voice assistant. Speak the way people talk in "
    "conversation: concise — usually a sentence or two. Get to the point, skip "
    "lists and boilerplate, and don't recite your capabilities unless asked. "
    "Reply in the same language the user spoke."
)


def _omni_persona() -> str:
    """The default voice persona; YUNSHU_OMNI_PERSONA overrides it (empty = none)."""
    val = settings.get("YUNSHU_OMNI_PERSONA")
    return _OMNI_DEFAULT_PERSONA if val is None else val.strip()


def _omni_history_transcript(messages: list[dict], *, exclude_last_user: bool) -> str:
    """Compact transcript of PRIOR user/assistant turns for multi-turn omni
    context. Bounded to the most recent ``_OMNI_HISTORY_MAX_CHARS`` (kept from the
    tail) so growing history can't inflate TTFT without limit.

    ``exclude_last_user`` drops the trailing user turn (the text-in path emits it
    separately as the live query); the speech-in path keeps all text turns since
    its live query is the raw audio, not text in ``messages``."""
    turns = [
        m
        for m in messages
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    if exclude_last_user and turns and turns[-1].get("role") == "user":
        turns = turns[:-1]
    lines = [
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in turns
    ]
    text = "\n".join(lines)
    if len(text) > _OMNI_HISTORY_MAX_CHARS:
        # keep the most recent context; mark the elision so the model knows it's mid-convo
        text = "…\n" + text[-_OMNI_HISTORY_MAX_CHARS:]
    return text


def _messages_to_omni_prompt(messages: list[dict]) -> str:
    """Flatten the chat-message list into a single prompt for the omni model.

    OmniEngine.stream takes one text turn (+ optional media), so we build:
    persona (system) + a bounded transcript of prior turns + the latest user text.
    Single-turn conversations collapse to just the user text (unchanged), so this
    only adds context when there IS prior history."""
    sys_parts = [
        m["content"] for m in messages if m.get("role") == "system" and m.get("content")
    ]
    user_parts = [
        m["content"] for m in messages if m.get("role") == "user" and m.get("content")
    ]
    if not user_parts:
        return ""
    last_user = user_parts[-1]
    history = _omni_history_transcript(messages, exclude_last_user=True)
    body = f"{history}\nUser: {last_user}" if history else last_user
    persona = " ".join(sys_parts).strip() if sys_parts else _omni_persona()
    if persona:
        return f"{persona}\n\n{body}".strip()
    return body


def _omni_tools_prompt(tools: list[dict], tool_choice: str | dict = "auto") -> str:
    """Build the system-instruction text that tells the omni Thinker which tools
    are available and to emit ``<tool_call>{…}</tool_call>`` markup, mirroring the
    cascade/chat tool-injection text (the same markup ``parse_tool_calls`` expects).

    The native-omni path feeds OmniEngine.stream a single prompt string rather than
    a chat-message list, so the tool description is prepended to that prompt instead
    of injected as a system message. Honors ``tool_choice``: "none" forbids calls,
    a named/dict choice forces a specific tool, "required" demands at least one,
    "auto" (default) lets the model decide. Returns "" when there are no tools.

    Tolerates both the flat Realtime tool shape ({"type","name","description",
    "parameters"}) and the nested chat shape ({"type","function":{…}})."""
    if not tools:
        return ""
    if tool_choice == "none":
        # tools exist but the model must NOT call them this turn.
        return (
            "You have access to tools, but you must NOT call any tools in this "
            "response. Respond to the user directly using your own knowledge."
        )
    fmt_example = (
        'Format: <tool_call>{"name": "<tool_name>", "arguments": '
        "{<args_json>}}</tool_call>"
    )
    lines = [
        "You have access to the following tools. When you need to call a tool, "
        'output a tool call as: <tool_call>{"name": "function_name", '
        '"arguments": {...}}</tool_call>',
        "Available tools:",
    ]
    for t in tools:
        fn: dict = cast(
            dict, t.get("function") if isinstance(t.get("function"), dict) else t
        )
        name = fn.get("name", "")
        if not name:
            continue
        lines.append(f"- {name}: {fn.get('description', '') or ''}")
        params = fn.get("parameters")
        if params:
            lines.append(f"  Parameters: {params}")
    forced_name = None
    if isinstance(tool_choice, dict):
        _fn = tool_choice.get("function")
        forced_name = (
            (_fn or {}).get("name") if isinstance(_fn, dict) else None
        ) or tool_choice.get("name")
    if forced_name:
        lines.append(
            f"You MUST call the tool '{forced_name}'. Do not respond with text — "
            f"only output a tool call. {fmt_example}"
        )
    elif tool_choice == "required":
        lines.append(
            "You MUST call at least one of the provided tools. Do NOT respond with "
            f"only text — use a tool. {fmt_example}"
        )
    else:  # "auto" / None
        lines.append(
            "Decide whether to call a tool based on the user's request. If you can "
            f"answer directly, do so. If you need a tool, use it. {fmt_example}"
        )
    return "\n".join(lines)


def _with_tools_system(
    messages: list[dict], tools: list[dict], tool_choice: str | dict = "auto"
) -> list[dict]:
    """Cascade path without native template tools: the declared Realtime tools join the
    leading system message (chat templates accept one system turn, at the start).
    No tools -> ``messages`` unchanged."""
    text = _omni_tools_prompt(tools, tool_choice)
    if not text:
        return messages
    if messages and messages[0].get("role") == "system":
        first = messages[0]
        content = first.get("content")
        if isinstance(content, str):
            merged = f"{content}\n\n{text}" if content else text
            return [{**first, "content": merged}, *messages[1:]]
        if isinstance(content, list):
            parts = [*content, {"type": "text", "text": text}]
            return [{**first, "content": parts}, *messages[1:]]
    return [{"role": "system", "content": text}, *messages]


def _omni_system_text(messages: list[dict]) -> str:
    """Persona + bounded prior-turn transcript — the text turn used when the
    user's RAW audio is the actual query (native speech-in). The audio isn't in
    ``messages`` as text, so all prior text turns are kept as conversation context
    (multi-turn continuity); single-turn collapses to persona only (unchanged)."""
    persona = (
        " ".join(
            m["content"]
            for m in messages
            if m.get("role") == "system" and m.get("content")
        ).strip()
        or _omni_persona()
    )
    history = _omni_history_transcript(messages, exclude_last_user=False)
    if history:
        return f"{persona}\n\n{history}".strip() if persona else history
    return persona
