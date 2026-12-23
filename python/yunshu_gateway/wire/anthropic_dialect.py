"""Anthropic Messages dialect rules that need no router state: content-block and cache-control rules,
thinking display, tool_choice / native-tool placement, context management (edits, compaction), version
rules and the error envelope."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from typing import TYPE_CHECKING

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from yunshu_engine import settings
from yunshu_engine.sse_frames import SSEFramer

from ..anthropic_context_edit import (
    ContextEditError,
    apply_edits,
    estimate_tokens,
)
from ..anthropic_context_edit import validate as validate_edits
from ..responses_context import ContextError
from ..x_yunshu import stamp_event
from .parsers.anthropic import (
    AnthropicMessage,
    AnthropicMessagesRequest,
)
from .parsers.anthropic import parse as _parse_anthropic
from .parsers.anthropic_messages import (
    convert_messages,
    extract_text,
    inline_staged,
    unlink_staged,
)
from .request import RequestError

if TYPE_CHECKING:
    from yunshu_engine.engine_protocols import GatewayEngine

    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)


def has_image_blocks(content: str | list[dict] | None) -> bool:
    """Check whether a message content contains any image blocks."""
    if not isinstance(content, list):
        return False
    for b in content:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "image":
            return True
        # Anthropic allows image content INSIDE a tool_result block (a tool
        # returning a screenshot). Recurse so the VLM path is selected even when the
        # ONLY image lives there — else has_images=False and the image is dropped.
        if b.get("type") == "tool_result":
            inner = b.get("content")
            if isinstance(inner, list) and any(
                isinstance(x, dict) and x.get("type") == "image" for x in inner
            ):
                return True
    return False


def clamped_thinking_budget(granted: int | None, max_tokens: int) -> int | None:
    """Thinking budget after the context clamp: strictly below ``max_tokens`` so the answer
    keeps at least one token (the request validator enforces budget_tokens < max_tokens)."""
    if granted is None:
        return None
    return min(granted, max(1, max_tokens - 1))


def model_reasons_natively(registry: EngineRegistry, model: str) -> bool:
    """True when the served model's card says its template reasons natively (opens <think>)."""
    try:
        from ..model_cards import engine_card, find_card

        card = find_card(registry, model) or engine_card(registry, None)
        return bool(card and card.reasoning.get("supported"))
    except Exception:  # noqa: BLE001 - a card problem must never break serving
        logger.debug("native reasoning lookup failed", exc_info=True)
        return False


def inject_thinking_instruction(
    registry: EngineRegistry, messages: list[dict], req
) -> bool:
    """Add the ``<think>`` format instruction a non-native model needs when thinking is enabled.

    A model whose template already opens ``<think>`` (card: reasoning.supported) reasons natively and is sent
    nothing. /v1/messages and count_tokens both call this, so the counted prompt is the sent prompt.
    Returns True when an instruction was added.
    """
    th = req.thinking
    if not (isinstance(th, dict) and th.get("type") == "enabled"):
        return False
    if model_reasons_natively(registry, req.model):
        return False
    budget = th.get("budget_tokens")
    instruction = (
        "\n\nIMPORTANT FORMAT REQUIREMENT: You MUST begin every reply with "
        "an opening <think> tag, write your private step-by-step reasoning, "
        "then write a closing </think> tag, and only after that produce the "
        "final user-facing answer. Do not skip these tags. "
        "Example shape: <think>...reasoning...</think>final answer."
    )
    if isinstance(budget, int) and budget > 0:
        instruction += (
            f" Keep the reasoning inside <think>...</think> to roughly {budget} tokens."
        )
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = (messages[0].get("content") or "") + instruction
    else:
        messages.insert(0, {"role": "system", "content": instruction.strip()})
    return True


def cacheable_prefix_token_count(plan) -> int:
    """Tokens Anthropic bills as cache_creation_input_tokens: the prefix written by the
    prompt-cache plan (``yunshu_engine.prompt_caching.mark_anthropic``). Tokens after the
    last breakpoint are plain input_tokens."""
    return int(plan.get("written", 0)) if plan else 0


def anthropic_cache_usage(
    prompt_tokens: int, cached_tokens: int, cacheable_prefix_tokens: int = 0
) -> tuple[int, int, int]:
    """Map our single `cached_tokens` signal to Anthropic's three usage counters,
    respecting the invariant input + cache_creation + cache_read == prompt_tokens
    (the old code double-counted: input_tokens=prompt AND cache_read=cached → 2×).

    - cache_read = tokens served from cache (the reused prefix).
    - cache_creation = the cacheable prefix being WRITTEN this turn (the prefix up to the
      last cache_control breakpoint, minus whatever was already served from cache), capped
      at the uncached remainder.
    - input_tokens = the rest (content AFTER the last breakpoint = plain input).

    Previously `cache_creation = ALL uncached` whenever breakpoints existed,
    which reported input_tokens=0 on a first cache_control request (the post-breakpoint
    content was wrongly billed as cache write). `cacheable_prefix_tokens` (0 when no
    breakpoints) now bounds cache_creation so the remainder stays input_tokens.
    Returns (input_tokens, cache_creation_input_tokens, cache_read_input_tokens).
    """
    from ..usage_shapes import client_prompt_tokens

    prompt = client_prompt_tokens(prompt_tokens)
    cache_read = max(0, min(int(cached_tokens or 0), prompt))
    uncached = prompt - cache_read
    writable = max(0, int(cacheable_prefix_tokens or 0) - cache_read)
    cache_creation = min(writable, uncached)
    input_tokens = uncached - cache_creation
    return input_tokens, cache_creation, cache_read


# ── Streaming tool-use helpers ──


def forced_by_grammar(tc) -> bool:
    """tool_choice any / tool that the tool-call grammar enforces."""
    return isinstance(tc, dict) and tc.get("type") in ("any", "tool")


def tool_choice_is_auto(tc) -> bool:
    return tc in (None, "auto") or (isinstance(tc, dict) and tc.get("type") == "auto")


def inject_tool_prompt(messages: list[dict], tool_prompt: str) -> list[dict]:
    """Append the generic tool instructions to the system message (or add one)."""
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] += tool_prompt
    else:
        messages.insert(0, {"role": "system", "content": tool_prompt.strip()})
    return messages


def apply_native_tools(req, engine: GatewayEngine) -> bool:
    """Hand the tool definitions to a chat template that renders them itself.

    Qwen3.x's template writes tools and calls in its own format (``<tool_call><function=...>``);
    the injected prompt asks for JSON, and a model caught between the two sometimes emits neither
    (measured: ``{"function": "WebSearch", ...}`` leaking as text). The VLM engine takes ``tools=``.
    Returns False when the engine cannot, and the
    generic prompt is injected instead.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema or {"type": "object", "properties": {}},
            },
        }
        for t in (req.tools or [])
    ]
    check = getattr(engine, "supports_native_tools", None)
    try:
        if callable(check) and check():
            req._native_tools = tools
            req._native_active = True
            return True
    except Exception:
        logger.debug("native tool support check failed", exc_info=True)
    return False


def drop_token_counters(req) -> None:
    """Remove Claude Code's per-turn ``<total_tokens>`` system messages before cache marking.

    ``mark_anthropic`` appends a marker to every text block, so a marked counter no longer matches the
    counter filter and used to be hoisted into the system prompt, growing it on every turn.
    """
    from yunshu_engine.message_adapter import is_token_counter_message

    def counter(m) -> bool:
        return is_token_counter_message({"role": m.role, "content": m.content})

    if any(counter(m) for m in req.messages):
        req.messages = [m for m in req.messages if not counter(m)]


def apply_clear_at(req: AnthropicMessagesRequest) -> None:
    """Beta `clear_at: "next_user_message"` on a system message: shown only for the user turn it
    follows. Once a later `user` message exists the message stays in the array (clients resend it
    unchanged) but is not rendered. System messages with no content (output_config only) carry
    nothing to render either."""
    msgs = req.messages
    last_user = max((i for i, m in enumerate(msgs) if m.role == "user"), default=-1)
    keep = [
        m
        for i, m in enumerate(msgs)
        if not (
            m.role == "system"
            and (
                (m.clear_at == "next_user_message" and i < last_user)
                or m.content is None
            )
        )
    ]
    if len(keep) != len(msgs):
        req.messages = keep


def expand_compaction_blocks(req: AnthropicMessagesRequest) -> None:
    """A `compaction` block the client sent back: everything before it is replaced by its
    summary (a user turn); a block with null content is a no-op and is dropped."""
    from ..responses_context import SUMMARY_PREFIX

    msgs = req.messages

    def blocks(m):
        return (
            [b for b in m.content if isinstance(b, dict)]
            if isinstance(m.content, list)
            else []
        )

    last = max(
        (
            i
            for i, m in enumerate(msgs)
            if any(
                b.get("type") == "compaction" and b.get("content") for b in blocks(m)
            )
        ),
        default=-1,
    )
    # A deliberate difference from Anthropic, which ignores all that stands before the block: the
    # task's picture stays, right behind the summary (where the compacting turn put it too).
    picture = next(
        (
            m
            for m in reversed(msgs[: max(last, 0)])
            if _plain_user(m) and has_image_blocks(m.content)
        ),
        None,
    )
    out: list[AnthropicMessage] = []
    for i, m in enumerate(msgs):
        if i < last and m.role != "system":
            continue
        if any(b.get("type") == "compaction" for b in blocks(m)):
            summary = next(
                (
                    b["content"]
                    for b in blocks(m)
                    if b.get("type") == "compaction" and b.get("content")
                ),
                None,
            )
            if i == last and summary:
                out.append(
                    AnthropicMessage(role="user", content=SUMMARY_PREFIX + summary)
                )
                if picture is not None:
                    out.append(picture)
            rest = [b for b in blocks(m) if b.get("type") != "compaction"]
            if not rest:
                continue
            m = m.model_copy(update={"content": rest})
        out.append(m)
    if out != msgs:
        req.messages = out


def _plain_user(m) -> bool:
    return m.role == "user" and not (
        isinstance(m.content, list)
        and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in m.content
        )
    )


def _text(m) -> str:
    if not isinstance(m.content, list):
        return m.content or ""
    return "\n".join(
        b.get("text", "")
        for b in m.content
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _user_words(m) -> str:
    """What the user typed in a message, also beside a tool result; the client's own
    ``<system-reminder>`` blocks are not the user's words."""
    if not isinstance(m.content, list):
        return m.content or ""
    return "\n".join(
        b.get("text", "")
        for b in m.content
        if isinstance(b, dict)
        and b.get("type") == "text"
        and not str(b.get("text", "")).lstrip().startswith("<system-reminder>")
    )


def _current_task(messages: list, summary_prefix: str, fits) -> str:
    """The user's own words for the current task: the newest ones, also those beside a tool
    result, as many as ``fits``, the newest always. An earlier summary hands on what it carried."""
    from ..responses_context import carried_task

    out: list[str] = []
    for m in reversed(messages):
        if m.role != "user":
            continue
        text = _user_words(m)
        summary = _plain_user(m) and text.startswith(summary_prefix)
        if summary:
            text = carried_task(text)
        if text:
            if out and not fits("\n\n".join([text, *out])):
                break
            out.insert(0, text)
        if summary:
            break
    return "\n\n".join(out)


def _unseen(messages: list, summary_prefix: str) -> list:
    """What the model has not read yet, sent as it is: the last assistant turn with its tool
    results and everything after them (or what follows the last assistant turn), a prefill
    included, and before it the last user message with an image."""
    end = len(messages) - 1
    while end >= 0 and messages[end].role == "assistant":
        end -= 1  # a prefill
    last = next((i for i in range(end, -1, -1) if messages[i].role == "assistant"), -1)
    start = last if last >= 0 else 0
    if not any(
        isinstance(m.content, list)
        and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in m.content
        )
        for m in messages[start + 1 :]
    ):
        start = last + 1
    tail = messages[start:]
    seen_image = next(
        (
            m
            for m in reversed(messages[:start])
            if _plain_user(m) and has_image_blocks(m.content)
        ),
        None,
    )
    if seen_image is not None and not any(
        _plain_user(m) and has_image_blocks(m.content) for m in tail
    ):
        tail = [seen_image, *tail]
    return [
        m
        for m in tail
        if not (m.role == "user" and _text(m).startswith(summary_prefix))
    ]


def _guidance(instructions: str | None, messages: list) -> str | None:
    """The client's instructions for the summary; with pictures, also to describe them."""
    if not any(has_image_blocks(m.content) for m in messages):
        return instructions
    note = "Describe every picture in the conversation in the summary."
    return f"{instructions}\n{note}" if instructions else note


def _as_next_turn(req: AnthropicMessagesRequest, request: Request):
    """The summary as the conversation's next turn: the same route, system, tools and messages, the summarize
    instruction last (the Responses form is ``responses_context.as_next_turn``)."""

    async def ask(guidance: str | None):
        from ..responses_context import (
            SUMMARY_PREFILL,
            hidden_run,
            implausibly_short,
            shaping_fields,
            summary_ask,
        )
        from ..routers.anthropic import create_message
        from ..server_tools.anthropic_loop import has_server_tools
        from ..x_yunshu import reserve_quota

        # the summary runs before the reply and a request holds its tokens once: the reply's own, not the summary's
        reserve_quota(req.max_tokens or 1 << 40)
        if has_server_tools(req):
            return None
        kept = shaping_fields(
            req,
            (
                "model",
                "system",
                "tools",
                "thinking",
                "reasoning_effort",
                "lora_adapter",
                "cache_control",
                "cache_salt",  # as in responses_context.as_next_turn
            ),
        )
        effort = (req.output_config or {}).get("effort")
        if effort is not None:  # its other key, ``format``, is a schema
            kept["output_config"] = {"effort": effort}
        choice = req.tool_choice
        if isinstance(choice, dict) and choice.get("type") in ("auto", "none"):
            kept["tool_choice"] = choice
        budget = (req.thinking or {}).get("budget_tokens") or 0
        try:
            sub = type(req)(
                **kept,
                messages=[
                    *req.messages,
                    AnthropicMessage(role="user", content=summary_ask(guidance)),
                ],
                stream=False,
                temperature=0.2,
                max_tokens=int(settings.get("YUNSHU_COMPACT_MAX_TOKENS")) + int(budget),
            )
            sub._answer_only = SUMMARY_PREFILL
            with hidden_run(request) as inner:
                resp = await create_message(sub, inner)
            body = json.loads(resp.body) if resp.status_code == 200 else {}
        except HTTPException as exc:
            if exc.status_code in (429, 499, 503):
                raise  # not a ContextError: the request ends here, no second summary
            logger.warning("compaction: the summary as a turn failed", exc_info=True)
            return None
        except Exception:
            logger.warning("compaction: the summary as a turn failed", exc_info=True)
            return None
        if resp.status_code in (429, 499, 503):
            message = "compaction summary request failed"
            with contextlib.suppress(Exception):
                message = json.loads(resp.body)["error"]["message"]
            raise HTTPException(resp.status_code, message)
        text = "".join(
            b.get("text", "")
            for b in body.get("content") or []
            if b.get("type") == "text"
        ).strip()
        if not text:
            logger.warning(
                "compaction: the summary as a turn gave no text (%s)", resp.status_code
            )
            return None
        u = body.get("usage") or {}
        cached = int(u.get("cache_read_input_tokens") or 0)
        prompt = (
            int(u.get("input_tokens") or 0)
            + cached
            + int(u.get("cache_creation_input_tokens") or 0)
        )
        out = int(u.get("output_tokens") or 0)
        if implausibly_short(out, prompt):
            logger.warning(
                "compaction: a %d-token summary of %d tokens is not taken", out, prompt
            )
            return None
        return text, {
            "input_tokens": prompt,
            "output_tokens": out,
            "total_tokens": prompt + out,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }

    return ask


async def compact_context(
    req: AnthropicMessagesRequest, request: Request, edit: dict, count, media=None
) -> dict | None:
    """`compact_20260112`: when the input crosses the trigger, the served model summarizes the
    earlier turns (the Responses compaction machinery) and the request continues from the
    summary. Returns {content, usage, pause} or None when the trigger was not crossed."""
    from ..anthropic_context_edit import COMPACT_DEFAULT_TRIGGER, tokens
    from ..responses_context import (
        KEPT_USER_TOKENS,
        PAIRS_HEADER,
        SUMMARY_PREFIX,
        TASK_HEADER,
        ContextError,
        cut_to,
        entries_from_messages,
        kept_budget,
        latest_pairs,
        summarize_history,
    )

    trigger = (edit.get("trigger") or {}).get("value", COMPACT_DEFAULT_TRIGGER)
    raw = [{"role": m.role, "content": m.content} for m in req.messages]
    size_before = await asyncio.to_thread(tokens, raw, count, media)
    if size_before <= trigger:
        return None
    covered = [m for m in req.messages if m.role != "system"]
    if len(covered) < 2:
        return None  # only the current message: nothing a summary could shorten
    if _text(covered[0]).startswith(SUMMARY_PREFIX) and not any(
        m.role == "assistant" for m in covered
    ):
        return None  # nothing new since the last summary: compacting again cannot help
    converted, staged = convert_messages(
        covered, has_images=any(has_image_blocks(m.content) for m in covered)
    )
    try:
        if (
            staged
        ):  # the summary call is an HTTP request, which takes no file:// picture
            converted = await asyncio.to_thread(inline_staged, converted, staged)
        summary, usage = await summarize_history(
            request,
            req.model,
            entries_from_messages(converted),
            None,
            _guidance(edit.get("instructions"), covered),
            as_turn=_as_next_turn(req, request),
            cache_salt=req.cache_salt,
        )
    except (
        ContextError
    ) as exc:  # it does not fit a summary call: the request may still fit
        logger.warning("compaction skipped: %s", exc)
        return None
    finally:
        unlink_staged(staged)
    # The block's summary is all the next request keeps of these messages (the client may drop
    # them too), so it carries the task and the newest tool results as text. The sections are
    # always written, so only our own headings can be read back.
    room = kept_budget(trigger)

    def size(text: str) -> int:
        return int(count(text))

    task = _current_task(covered, SUMMARY_PREFIX, lambda t: size(t) <= KEPT_USER_TOKENS)
    summary += TASK_HEADER + cut_to(task, KEPT_USER_TOKENS, size)
    unseen = _unseen(covered, SUMMARY_PREFIX)
    # This turn leaves out the kept results it sends as they are (the block has them all, for the
    # turns after): the text up to the results is the same in both.
    sent = {
        b.get("tool_use_id")
        for m in unseen
        if isinstance(m.content, list)
        for b in m.content
        if isinstance(b, dict) and b.get("type") == "tool_result"
    }

    def with_pairs(messages: list[dict]) -> str:
        pairs = latest_pairs(messages, room, size)
        return summary + PAIRS_HEADER + pairs if pairs else summary

    block = with_pairs(converted)
    turn = with_pairs([m for m in converted if m.get("tool_call_id") not in sent])
    messages = [
        *[m for m in req.messages if m.role == "system"],
        AnthropicMessage(role="user", content=SUMMARY_PREFIX + turn),
        *unseen,
    ]
    sent_raw = [{"role": m.role, "content": m.content} for m in messages]
    if await asyncio.to_thread(tokens, sent_raw, count, media) >= size_before:
        return None  # nothing gained: never a bigger request than the client's own
    req.messages = messages
    summary = block
    return {
        "content": summary,
        "usage": usage,
        "pause": bool(edit.get("pause_after_compaction")),
    }


async def apply_context_management(
    registry: EngineRegistry,
    req: AnthropicMessagesRequest,
    request: Request | None = None,
) -> tuple[list[dict] | None, dict | None]:
    """Round-tripped compaction blocks, then the request's context edits over its messages.
    (applied_edits | None when none were asked for, compaction | None)."""
    from ..anthropic_context_edit import COMPACT_EDIT

    expand_compaction_blocks(req)
    if not (req.context_management or {}).get("edits"):
        return None, None
    edits = validate_edits(req.context_management)
    count = estimate_tokens
    media = None
    try:
        engine = await resolve_engine(registry, req.model)
        tok = getattr(engine, "_tokenizer", None)
        if tok is not None:
            count = lambda text: len(tok.encode(text))  # noqa: E731
        processor = getattr(engine, "_processor", None)
        if (
            processor is not None
        ):  # what this model's processor makes of a picture's size
            from yunshu_engine.media_tokens import make_media_token_counter

            media = make_media_token_counter(
                processor, getattr(engine, "_config", None)
            )
    except Exception:  # the estimate is enough; the generation path reports a bad model
        logger.debug("context edit: no tokenizer, estimating", exc_info=True)
    msgs, applied = apply_edits(
        [{"role": m.role, "content": m.content} for m in req.messages],
        req.context_management,
        count,
    )
    if applied:
        for m, new in zip(req.messages, msgs, strict=True):
            m.content = new["content"]
    compaction = None
    compact = next((e for e in edits if e["type"] == COMPACT_EDIT), None)
    if compact is not None and request is not None:
        compaction = await compact_context(req, request, compact, count, media)
    return applied, compaction


def compaction_iterations(compaction: dict, usage: dict | None) -> list[dict]:
    u = compaction["usage"]
    zero = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    out = [
        {
            "type": "compaction",
            "input_tokens": u.get("input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0),
            **zero,
        }
    ]
    if usage is not None:
        out.append(
            {
                "type": "message",
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                **zero,
            }
        )
    return out


def compaction_message(req: AnthropicMessagesRequest, compaction: dict):
    """`pause_after_compaction`: the response is the compaction block alone, stop_reason compaction."""
    block = {"type": "compaction", "content": compaction["content"]}
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "iterations": compaction_iterations(compaction, None),
    }
    msg = {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": req.model,
        "content": [block],
        "stop_reason": "compaction",
        "stop_sequence": None,
        "usage": usage,
    }
    if not req.stream:
        return JSONResponse(msg)

    def sse(name, data):
        stamp_event(data)
        return (
            f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
        )

    async def frames():
        yield sse(
            "message_start",
            {
                "type": "message_start",
                "message": {**msg, "content": [], "stop_reason": None},
            },
        )
        yield sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "compaction", "content": None},
            },
        )
        yield sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "compaction_delta", "content": block["content"]},
            },
        )
        yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
        yield sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "compaction", "stop_sequence": None},
                "usage": usage,
            },
        )
        yield sse("message_stop", {"type": "message_stop"})

    return StreamingResponse(frames(), media_type="text/event-stream")


def report_context_management(
    result, applied: list[dict] | None, compaction: dict | None = None
):
    """`context_management.applied_edits` on the message (non-stream) or its message_delta, and
    a leading `compaction` block (with `usage.iterations`) when the context was compacted."""
    body = {"applied_edits": applied or []}
    block = (
        {"type": "compaction", "content": compaction["content"]} if compaction else None
    )
    if isinstance(result, StreamingResponse):
        inner = result.body_iterator

        async def tagged():
            framer = SSEFramer()

            def frame(name, data):
                return (
                    f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                ).encode()

            async for chunk in inner:
                for fr in framer.feed(chunk):
                    try:
                        ev = json.loads(fr.data)
                    except ValueError:
                        yield fr.raw
                        continue
                    raw = fr.raw[:-2]
                    kind = ev.get("type") if isinstance(ev, dict) else None
                    if block is not None and isinstance(ev.get("index"), int):
                        ev["index"] += 1  # the compaction block took index 0
                    if kind == "message_delta":
                        ev["context_management"] = body
                        if compaction:
                            u = ev.setdefault("usage", {})
                            u["iterations"] = compaction_iterations(compaction, u)
                    if kind in ("message_delta",) or (
                        block is not None
                        and kind
                        in (
                            "content_block_start",
                            "content_block_delta",
                            "content_block_stop",
                        )
                    ):
                        raw = frame(kind, ev)[:-2]
                    yield raw + b"\n\n"
                    if kind == "message_start" and block is not None:
                        yield frame(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {
                                    "type": "compaction",
                                    "content": None,
                                },
                            },
                        )
                        yield frame(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {
                                    "type": "compaction_delta",
                                    "content": block["content"],
                                },
                            },
                        )
                        yield frame(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": 0},
                        )
            tail = framer.finish()
            if tail is not None:
                yield tail.raw

        result.body_iterator = tagged()
    elif isinstance(result, JSONResponse) and result.status_code == 200:
        data = json.loads(bytes(result.body))
        if isinstance(data, dict) and data.get("type") == "message":
            data["context_management"] = body
            if compaction is not None and block is not None:
                data["content"] = [block, *data.get("content", [])]
                data.setdefault("usage", {})["iterations"] = compaction_iterations(
                    compaction, data["usage"]
                )
            result.body = json.dumps(data, ensure_ascii=False).encode()
            result.headers["content-length"] = str(len(result.body))
    return result


def version_error(req: AnthropicMessagesRequest, request: Request):
    """400 for the 2026-10-21 rules (document in assistant, citations in user) or None."""
    from ..anthropic_version import is_strict, validate_messages

    if not is_strict(request.headers.get("anthropic-version")):
        return None
    msg = validate_messages(req.messages)
    if msg is None:
        return None
    return JSONResponse(
        status_code=400,
        content={
            "type": "error",
            "error": {"type": "invalid_request_error", "message": msg},
        },
    )


async def begin(req: AnthropicMessagesRequest, request: Request):
    """What every Messages request does before it is prepared: version check, ``clear_at``, sampling
    defaults, context management. ``(early_response | None, applied_edits, compaction)``."""
    registry = request.app.state.registry
    if (bad := version_error(req, request)) is not None:
        return bad, None, None
    apply_clear_at(req)
    from ..sampling_defaults import resolve_sampling

    resolve_sampling(registry, req)
    try:
        applied_edits, compaction = await apply_context_management(
            registry, req, request
        )
    except ContextEditError as exc:
        return anthropic_error(400, "invalid_request_error", str(exc)), None, None
    except ContextError as exc:
        return anthropic_error(exc.status, "api_error", str(exc)), None, None
    if compaction is not None and compaction["pause"]:
        return compaction_message(req, compaction), None, None
    from yunshu_engine.decode_tail_policy import (
        anthropic_echoes_reasoning,
        set_request_echo,
    )

    set_request_echo(anthropic_echoes_reasoning(req.messages))
    return None, applied_edits, compaction


def anthropic_error(status: int, kind: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"type": "error", "error": {"type": kind, "message": message}},
    )


def hide_thinking(req: AnthropicMessagesRequest) -> bool:
    # Local models expose reasoning, not Claude's separate progress-update channel.
    # Neither omitted nor updates is permission to return that reasoning text.
    return (req.thinking or {}).get("display") in ("omitted", "updates")


async def thinking_events(body, req: AnthropicMessagesRequest):
    """Apply the public display policy across ordinary, document and server-tool streams.

    Keep byte fragments until a complete SSE frame, so splitting a UTF-8 codepoint
    never corrupts text. Preserve unknown frames and keepalives verbatim. Local
    reasoning uses the same local opaque envelope as Responses when hidden, so
    clients can replay it without losing reasoning continuity. This is not a
    cryptographic Claude signature. Visible reasoning retains an empty signature.
    """
    framer = SSEFramer()
    thinking: dict[int, dict] = {}
    hide = hide_thinking(req)

    def frame(event):
        return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode()

    async for chunk in body:
        for fr in framer.feed(chunk):
            raw = fr.raw[:-2]
            # No thinking block open and no thinking block can start in this frame: pass it
            # through without parsing (same bytes the parse path would yield).
            if not thinking and b'"thinking"' not in raw and b"\\u" not in raw:
                yield raw + b"\n\n"
                continue
            try:
                event = json.loads(fr.data)
            except (ValueError, UnicodeDecodeError):
                yield raw + b"\n\n"
                continue
            if not isinstance(event, dict):
                yield raw + b"\n\n"
                continue
            kind, index = event.get("type"), event.get("index")
            if not isinstance(index, int):  # message-level events pass through
                yield raw + b"\n\n"
                continue
            if (
                kind == "content_block_start"
                and event.get("content_block", {}).get("type") == "thinking"
            ):
                block = event["content_block"]
                thinking[index] = {
                    "signed": False,
                    "empty_sent": False,
                    "signature": block.get("signature", ""),
                    "reasoning": [block.get("thinking", "")] if hide else [],
                }
                if hide and block.get("thinking"):
                    block["thinking"] = ""
                    yield frame(event)
                    continue
            state = thinking.get(index)
            if state is not None:
                delta = event.get("delta", {})
                if (
                    kind == "content_block_delta"
                    and delta.get("type") == "signature_delta"
                ):
                    state["signed"] = True
                elif (
                    kind == "content_block_delta"
                    and delta.get("type") == "thinking_delta"
                    and hide
                ):
                    state["reasoning"].append(delta.get("thinking", ""))
                    if not state["empty_sent"]:
                        delta["thinking"] = ""
                        yield frame(event)
                        state["empty_sent"] = True
                    continue
                elif kind == "content_block_stop":
                    if hide and not state["empty_sent"]:
                        yield frame(
                            {
                                "type": "content_block_delta",
                                "index": index,
                                "delta": {"type": "thinking_delta", "thinking": ""},
                            }
                        )
                    if not state["signed"]:
                        from ..reasoning_token import seal_reasoning

                        signature = state["signature"]
                        if hide and not signature and any(state["reasoning"]):
                            signature = seal_reasoning("".join(state["reasoning"]))
                        yield frame(
                            {
                                "type": "content_block_delta",
                                "index": index,
                                "delta": {
                                    "type": "signature_delta",
                                    "signature": signature,
                                },
                            }
                        )
                    del thinking[index]
            yield raw + b"\n\n"
    tail = framer.finish()
    if tail is not None:
        yield tail.raw


async def unlink_after(body, paths: list[str]):
    try:
        async for chunk in body:
            yield chunk
    finally:
        unlink_staged(paths)


async def resolve_engine(registry: EngineRegistry, model_id: str):
    """Resolve the engine serving ``model_id``."""
    engine = registry.get_engine()

    # Single-model mode serves the loaded model under ANY requested name (placeholder),
    # like /chat/completions and /v1/responses — accept the global engine when it's up
    # instead of 404-ing on a model-id mismatch (e.g. the default "local"). Only fall
    # through to the model manager (multi-model mode, where registry.get_engine() is None).
    if engine is not None and engine.is_loaded:
        return engine

    # Multi-model mode
    try:
        return await registry.get_engine_for_model(model_id)
    except Exception as exc:
        if registry.model_manager is None:
            raise HTTPException(
                status_code=503, detail="Engine not initialized"
            ) from None
        logger.warning("messages: model %s not served: %s", model_id, exc)
        raise registry.resolution_error(model_id, exc) from None


def canonical(req, engine: GatewayEngine, **kw):
    """The request's canonical form; a bad field is a 400 invalid_request_error."""
    try:
        return _parse_anthropic(req, engine, **kw)
    except RequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def format_anthropic_logprobs(logprobs_list: list[dict] | None) -> list[dict] | None:
    """Format per-token logprobs from GenerationOutput into Anthropic Messages format.

    Anthropic returns logprobs as an array in each text content block:
    [{"token": str, "logprob": float, "top_logprobs": [{"token": str, "logprob": float}, ...]}]

    Returns None if no valid logprobs entries are found.
    """
    # Type/length guard (not truthiness): a raw mx.array would raise on `not x`.
    if not isinstance(logprobs_list, (list, tuple)) or len(logprobs_list) == 0:
        return None
    entries = []
    for lp_entry in logprobs_list:
        if not isinstance(lp_entry, dict):
            continue
        top_lps = lp_entry.get("top_logprobs", [])
        decoded_top = [
            {"token": tlp.get("token", ""), "logprob": tlp.get("logprob", 0.0)}
            for tlp in top_lps
        ]
        entries.append(
            {
                "token": lp_entry.get("token", ""),
                "logprob": lp_entry.get("logprob", 0.0),
                "top_logprobs": decoded_top,
            }
        )
    return entries if entries else None


def resolve_file_refs(req, file_access):
    """``(req, None)`` with Files API references inlined, or ``(req, error_response)`` when a file the
    caller may not see (or that is gone) is referenced."""
    from ..file_refs import FileRefError, has_file_refs
    from ..file_refs import resolve_file_refs as _resolve

    if not (
        has_file_refs([m.content for m in req.messages]) or has_file_refs(req.system)
    ):
        return req, None
    try:
        with file_access():
            req = req.model_copy(
                update={
                    "messages": [
                        AnthropicMessage(role=m.role, content=_resolve(m.content))
                        for m in req.messages
                    ],
                    "system": _resolve(req.system),
                }
            )
    except FileRefError as exc:
        return req, anthropic_error(
            exc.status,
            "not_found_error" if exc.status == 404 else "invalid_request_error",
            exc.message,
        )
    return req, None


def lift_system(messages: list[dict], req) -> list[dict]:
    """One canonical system message: the top-level ``system`` field, then the leading
    ``role="system"`` entries of ``messages``. ``place_instructions`` decides where later ones go, the rule Chat and
    Responses use too."""
    from yunshu_engine.message_adapter import note_text, place_instructions

    messages = place_instructions(messages)
    _all_system: list[str] = []
    if req.system:
        _all_system.append(
            extract_text(req.system) if isinstance(req.system, list) else req.system
        )
    if messages and messages[0].get("role") == "system":
        _all_system.append(note_text(messages.pop(0).get("content")))
    _all_system = [p for p in _all_system if p]
    if _all_system:
        req.system = "\n\n".join(_all_system)
        # Re-prepend ONE canonical system message so it actually reaches the
        # engine — `messages` is what generation consumes (the lift moved it out).
        messages.insert(0, {"role": "system", "content": req.system})
    return messages


def apply_thinking_mode(registry, messages: list[dict], req) -> None:
    """Thinking-mode prompt injection and forced ``<think>`` grammar for ``thinking={enabled}``."""
    if (
        req.thinking
        and isinstance(req.thinking, dict)
        and req.thinking.get("type") == "enabled"
    ):
        # A model whose template already opens <think> (card: reasoning.supported)
        # reasons natively: enable_thinking/thinking_budget reach its template, and
        # a prompt instruction or regex grammar would only fight it. Models without
        # native reasoning get the instruction (and, without tools, the grammar).
        _native_reasoning = model_reasons_natively(registry, req.model)
        inject_thinking_instruction(registry, messages, req)
        # Always emit a thinking block (empty placeholder if the model stayed silent):
        # Anthropic returns one whenever thinking={enabled}.
        req._thinking_prompt_injected = True
        if not _native_reasoning:
            # When there are no tools and no explicit grammar already requested,
            # force the model to start with <think>...</think> via a regex
            # grammar. This is the most reliable way to guarantee the Anthropic
            # response contains a "thinking" content block.
            if (
                not req.tools
                and getattr(req, "json_schema", None) is None
                and getattr(req, "grammar", None) is None
                and getattr(req, "response_format", None) is None
            ):
                req._forced_thinking_grammar = {
                    "type": "regex",
                    # Require at least one non-trivial character inside <think>...</think>
                    # so the model can't satisfy the grammar with an empty block.
                    "pattern": r"<think>[\s\S]+?</think>[\s\S]*",
                }


def plan_tool_prompt(req, messages: list[dict]) -> list[dict]:
    """Where the request's tools go: the generic tool prompt is injected into ``messages`` or held
    (``req._tool_prompt_pending``) until the engine is known; ``tool_choice`` flags land on ``req``."""
    if req.tools:
        tool_prompt = (
            "\n\nYou have access to the following tools. When you need to call a tool, "
        )
        tool_prompt += 'output a tool call in the following format:\n<tool_call>{"name": "...", "arguments": {...}}</tool_call>\n\n'
        tool_prompt += "Available tools:\n"
        for tool in req.tools:
            tool_prompt += f"- {tool.name}"
            if tool.description:
                tool_prompt += f": {tool.description}"
            if tool.input_schema:
                tool_prompt += f"\n  Parameters: {tool.input_schema}"
            tool_prompt += "\n"

        # Track grammar enforcement for "any" / "tool" tool_choice — pure
        # prompt-injection ("You MUST call …") is advisory; LLMs frequently
        # ignore it and emit prose. Attach a regex grammar that forces the
        # first emitted text to begin with <tool_call> markup.
        _forced_tool_grammar: dict | None = None
        if req.tool_choice:
            if isinstance(req.tool_choice, dict):
                tc_type = req.tool_choice.get("type", "")
                if tc_type == "none":
                    req._suppress_tools = True
                    tool_prompt = ""
                elif tc_type == "any":
                    # prompt-only enforcement (the regex DFA path
                    # returns empty allowed_tokens mid-generation → premature
                    # EOS). Strengthen the prompt with explicit
                    # listing of tool names and a forbidden-prefix rule, so
                    # the model is much less likely to ignore "any" even with
                    # benign prompts like "Hello there." (where the model
                    # would otherwise default to chitchat).
                    # req.tools is List[AnthropicTool] (Pydantic
                    # model), not List[dict] — use attribute access. Fall back
                    # to .get() for dict-shaped inputs (some callers pass raw
                    # dicts before Pydantic validation in custom flows).
                    def _tool_name(t: object) -> str:
                        name = getattr(t, "name", None)
                        if name is None and isinstance(t, dict):
                            name = t.get("name")
                        return str(name or "")

                    tool_names = ", ".join(
                        n for n in (_tool_name(t) for t in (req.tools or [])) if n
                    )
                    tool_prompt += (
                        f"\nCRITICAL: The caller set tool_choice=any. You MUST invoke "
                        f"EXACTLY ONE of the following tools regardless of what the user said: {tool_names}. "
                        "Do NOT respond with text-only content. The FIRST tokens of your reply MUST be `<tool_call>`. "
                        "Format exactly (no prose before or after):\n"
                        '<tool_call>{"name": "<tool>", "arguments": {<args>}}</tool_call>\n'
                    )
                elif tc_type == "tool":
                    forced = req.tool_choice.get("name")
                    if forced:
                        # the regex grammar for `<tool_call>{...}</tool_call>`
                        # with lazy `[\s\S]*?` was confusing the DFA's
                        # valid-next-chars probe — get_allowed_tokens() returned
                        # [] mid-generation, triggering the ConstrainedSampler's
                        # EOS-fallback at token 11 with stop_reason=end_turn.
                        # Result: forced tool stream emitted only
                        # `<tool_call>{"name": "X", "` and stopped.
                        # Switch to prompt-only enforcement: strongly request the
                        # `<tool_call>{...}</tool_call>` format in the system
                        # prompt + emit explicit JSON template, then rely on
                        # the model's tool formats + ToolCallStreamer to parse the
                        # output. The "auto" path uses this exact strategy and
                        # produces valid tool_use blocks reliably.
                        tool_prompt += (
                            f"\nYou MUST call the tool '{forced}'. Emit ONLY a tool call, "
                            f"no prose. Format exactly:\n"
                            f'<tool_call>{{"name": "{forced}", "arguments": {{<args>}}}}</tool_call>\n'
                        )
                        # NOTE: _forced_tool_grammar deliberately NOT set — the
                        # prompt + parser is enough; the regex DFA path causes
                        # premature EOS for complex patterns.
                # {"type": "auto"} is the default — no additional prompt needed
            elif req.tool_choice == "any":
                # same prompt-only switch as the dict-form "any".
                tool_prompt += (
                    "\nYou MUST call at least one tool. Do NOT respond with only text. "
                    "Format exactly:\n"
                    '<tool_call>{"name": "<tool>", "arguments": {<args>}}</tool_call>\n'
                )
            elif req.tool_choice == "none":
                req._suppress_tools = True
                tool_prompt = ""

        # Stash the forced grammar so _non_stream_*/_stream_* can pass it
        # through to engine.generate via json_schema.
        if _forced_tool_grammar is not None:
            req._forced_tool_grammar = _forced_tool_grammar

        if tool_prompt:
            if tool_choice_is_auto(req.tool_choice) or forced_by_grammar(
                req.tool_choice
            ):
                # Decided after the engine is known: a chat template that renders `tools` itself
                # (Qwen3.x) gets the definitions natively, in the model's own tool-call format;
                # otherwise this generic prompt is injected.
                req._tool_prompt_pending = tool_prompt
            else:
                messages = inject_tool_prompt(messages, tool_prompt)
    return messages


async def check_prefill(req, messages: list[dict], engine: GatewayEngine) -> None:
    """Reject a prompt over the context window (400) or too large to prefill (413); clamp the output
    and thinking budgets to what is left of the window."""
    try:
        from ..streaming import validate_context_window, validate_prefill_memory
        from ..token_budget import count_prompt_tokens_async

        _pf_tok = getattr(engine, "_tokenizer", None) or getattr(
            engine, "tokenizer", None
        )
        _pf_est = await count_prompt_tokens_async(messages, _pf_tok)
        if getattr(req, "_native_active", False):
            # native tool schemas are rendered by the template, outside `messages`
            from ..token_budget import estimate_tools_tokens

            _pf_est += estimate_tools_tokens(req.tools)
        validate_context_window(_pf_est, req.model, engine)
        validate_prefill_memory(_pf_est)
        from ..token_budget import plan_for_engine

        _th = req.thinking.get("budget_tokens") if req.thinking else None
        _tb = plan_for_engine(_pf_est, req.max_tokens, _th, req.model, engine)
        if _tb is not None and _tb.clamped:
            # prompt + thinking + answer must fit the window: grant what is left
            req.max_tokens = _tb.max_tokens_granted
            if _th is not None and req.thinking is not None:
                req.thinking = {
                    **req.thinking,
                    # the validator's own rule: budget_tokens < max_tokens
                    "budget_tokens": clamped_thinking_budget(
                        _tb.thinking_budget_granted, req.max_tokens
                    ),
                }
    except HTTPException:
        raise
    except Exception:
        logger.debug("anthropic prefill validation skipped", exc_info=True)
