"""What the model read for each hosted tool call, so a rebuilt turn is byte-identical to it.

A client sends a hosted call back without its result (Responses ``store: false``) or as result
blocks that hold less than the model read (Messages: no query, no error message). Rebuilding the
turn from those alone changes the prompt from the first search on: the prefix cache misses and
the model no longer has the results. The text (and, on Responses, the call's arguments) is kept
here per caller, in memory, least recently used first out.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, NamedTuple

from yunshu_engine.request_tracker import current_actor

MAX_ENTRIES = 4096
MAX_CHARS = 32 * 1024 * 1024
# Responses items whose pair (call, result) is rebuilt from here; shell and client tools are not.
ITEM_TYPES = (
    "web_search_call",
    "file_search_call",
    "code_interpreter_call",
    "image_generation_call",
    "mcp_call",
)


class Replay(NamedTuple):
    text: str
    call_id: str = ""
    name: str = ""
    args: str = ""
    is_error: bool = False
    mark: str = ""  # what the client must send back unchanged for the text to apply


_lock = threading.Lock()
_entries: OrderedDict[tuple[str, str], Replay] = OrderedDict()
_chars = 0


def clear() -> None:
    global _chars
    with _lock:
        _entries.clear()
        _chars = 0


def actor() -> str:
    from ..audit import resolve_actor

    return current_actor.get() or resolve_actor(None)


def put(owner: str, key: str, entry: Replay) -> None:
    global _chars
    with _lock:
        old = _entries.pop((owner, key), None)
        _chars += len(entry.text) - (len(old.text) if old else 0)
        _entries[(owner, key)] = entry
        while _entries and (len(_entries) > MAX_ENTRIES or _chars > MAX_CHARS):
            _chars -= len(_entries.popitem(last=False)[1].text)


def get(owner: str, key: str) -> Replay | None:
    with _lock:
        hit = _entries.get((owner, key))
        if hit is not None:
            _entries.move_to_end((owner, key))
        return hit


def block_mark(content: Any) -> str:
    """A result block's content, ignoring null fields an SDK round trip may add or drop."""

    def bare(v):
        if isinstance(v, dict):
            return {k: bare(x) for k, x in v.items() if x is not None}
        return [bare(x) for x in v] if isinstance(v, list) else v

    return hashlib.sha256(
        json.dumps(bare(content), sort_keys=True).encode()
    ).hexdigest()


def _signature(item: dict) -> str:
    action = item.get("action") or {}
    return json.dumps(
        [
            item.get("type"),
            [action.get(k) for k in ("type", "query", "url", "pattern")],
            item.get("queries"),
            item.get("code"),
            item.get("name"),
            item.get("arguments"),
            item.get("revised_prompt"),
        ],
        sort_keys=True,
    )


def _user_text(item: dict) -> str | None:
    if (item.get("type") or "message") != "message" or item.get("role") != "user":
        return None
    content = item.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(
        str(p.get("text", "")) for p in content or [] if isinstance(p, dict)
    )


def position_key(before: list[dict], item: dict) -> str:
    """A key for an item sent back without its id (Codex keeps our prefixed ids; other clients
    may not): what it asks for, the user messages ahead of it, and how often the same call was
    already made since the last one."""
    sig, users, nth = _signature(item), [], 0
    for prior in before:
        text = _user_text(prior)
        if text is not None:
            users.append(text)
            nth = 0
        elif prior.get("type") == item.get("type") and _signature(prior) == sig:
            nth += 1
    return "at:" + hashlib.sha256(json.dumps([users, sig, nth]).encode()).hexdigest()
