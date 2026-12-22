"""Local store behind the OpenAI Conversations API.

Layout under the store root (default ``~/.yunshu/conversations``)::

    <conv_id>.json   {"id", "object", "created_at", "metadata", "items": [...]}

A conversation records the actor that created it (``owner``: ``owner`` for the static token or
auth-disabled mode, ``key:<id>`` for a managed key). :meth:`check_access` hides one from every
other infer key as not found; admin-scope keys and the owner see all, and conversations stored
before this field existed stay open.

One JSON file per conversation; every write is atomic (temp file + ``os.replace``) and serialised by a
process-wide lock. Ids are validated against a strict pattern before they touch a path, so traversal
is impossible. Items are kept in insertion order (oldest first); the API layer reverses for ``desc``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, cast

from yunshu_engine import settings

from .stores._jsonstore import (
    StoreError,
    atomic_write,
    atomic_write_json,
    cut_torn_line,
)
from .stores._jsonstore import check_metadata as _check_metadata
from .stores._jsonstore import new_id as _new_id

_ID_RE = re.compile(r"^conv_[0-9a-f]{24}$")
logger = logging.getLogger(__name__)
_lock = threading.RLock()

MAX_CREATE_ITEMS = 20

_ITEM_PREFIX = {
    "message": "msg",
    "function_call": "fc",
    "function_call_output": "fco",
    "reasoning": "rs",
    "web_search_call": "ws",
    "mcp_call": "mcp",
    "mcp_list_tools": "mcpl",
    "mcp_approval_request": "mcpr",
    "mcp_approval_response": "mcpa",
    "compaction": "cmp",
    "custom_tool_call": "ctc",
    "custom_tool_call_output": "ctco",
}


class ConversationError(StoreError):
    """Store-level error carrying an HTTP status and OpenAI error code."""


class ConversationNotFound(ConversationError):  # noqa: N818
    def __init__(self, conv_id: str):
        super().__init__(
            404,
            f"Conversation '{str(conv_id)[:80]}' not found",
            "conversation_not_found",
        )


class ItemNotFound(ConversationError):  # noqa: N818
    def __init__(self, item_id: str):
        super().__init__(404, f"Item '{str(item_id)[:80]}' not found", "item_not_found")


def new_id() -> str:
    return _new_id("conv")


def valid_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_RE.match(value))


def item_id_for(kind: str) -> str:
    return f"{_ITEM_PREFIX.get(kind, 'item')}_{secrets.token_hex(12)}"


def check_metadata(metadata: Any) -> dict[str, str]:
    return _check_metadata(metadata, ConversationError)


def _norm_content(content: Any, role: str) -> list[dict]:
    text_type = "output_text" if role == "assistant" else "input_text"
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": text_type, "text": content}]
    if not isinstance(content, list):
        raise ConversationError(
            400, "content must be a string or an array", "invalid_type", "content"
        )
    parts: list[dict] = []
    for p in content:
        if isinstance(p, str):
            parts.append({"type": text_type, "text": p})
        elif isinstance(p, dict):
            q = dict(p)
            if q.get("type") == "text" or not q.get("type") and "text" in q:
                q["type"] = text_type
            parts.append(q)
        else:
            raise ConversationError(
                400, "content parts must be objects", "invalid_type", "content"
            )
    return parts


def normalize_item(item: Any) -> dict:
    """Validate one input item and give it the stored shape (id, status, normalised content)."""
    if not isinstance(item, dict):
        raise ConversationError(400, "items must be objects", "invalid_type", "items")
    it = copy.deepcopy(item)
    kind = it.get("type") or ("message" if "role" in it or "content" in it else None)
    if not kind or not isinstance(kind, str):
        raise ConversationError(
            400, "each item needs a 'type'", "missing_required_parameter", "items"
        )
    it["type"] = kind
    if kind == "message":
        role = it.get("role") or "user"
        if role not in ("user", "assistant", "system", "developer"):
            raise ConversationError(
                400, f"invalid message role '{role}'", "invalid_value", "items"
            )
        it["role"] = role
        it["content"] = _norm_content(it.get("content"), role)
        it.setdefault("status", "completed")
    if not it.get("id"):
        it["id"] = item_id_for(kind)
    return it


def _line(item: dict) -> bytes:
    return json.dumps(item, ensure_ascii=False).encode() + b"\n"


class ConversationStore:
    def __init__(self, root: Path, max_items: int = 10000):
        self.root = Path(root)
        self.max_items = int(max_items)
        self.root.mkdir(parents=True, exist_ok=True)
        self.gc()

    def gc(self, grace_seconds: float = 600.0) -> int:
        """Delete ``.tmp`` leftovers from a crash mid-save (older than the grace)."""
        removed = 0
        cutoff = time.time() - grace_seconds
        for p in self.root.glob(".*.tmp"):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
            except OSError:
                pass
        return removed

    # -- persistence ---------------------------------------------------------
    def _path(self, conv_id: str) -> Path:
        if not valid_id(conv_id):
            raise ConversationNotFound(conv_id)
        return self.root / f"{conv_id}.json"

    def _load(self, conv_id: str) -> dict:
        path = self._path(conv_id)
        try:
            with open(path, encoding="utf-8") as fh:
                return cast(dict, json.load(fh))
        except (FileNotFoundError, json.JSONDecodeError):
            raise ConversationNotFound(conv_id) from None

    def _save(self, rec: dict) -> None:
        atomic_write_json(self._path(rec["id"]), rec)

    # A conversation written by this version keeps its small header (id, owner, metadata, item count) in
    # <id>.json and its items in <id>.items, one JSON object per line, so a turn appends lines instead of
    # re-reading and re-writing everything. A file that still has an inline "items" list is read as before and
    # moved to the split layout on its next write.
    def _items_path(self, conv_id: str) -> Path:
        return self.root / f"{conv_id}.items"

    def _read_items(self, rec: dict) -> list[dict]:
        if "items" in rec:
            return list(rec["items"])
        items: list[dict] = []
        try:
            raw = self._items_path(rec["id"]).read_bytes()
        except FileNotFoundError:
            return items
        for line in raw.split(b"\n"):
            if line:
                try:
                    items.append(json.loads(line))
                except ValueError:
                    logger.warning("conversation %s: skipped a damaged line", rec["id"])
        return items

    @staticmethod
    def _count(rec: dict) -> int:
        return len(rec["items"]) if "items" in rec else int(rec.get("item_count", 0))

    def _write_items(self, rec: dict, items: list[dict]) -> None:
        """Replace the items of ``rec`` (header rewritten without an inline list)."""
        atomic_write(self._items_path(rec["id"]), b"".join(_line(i) for i in items))
        rec.pop("items", None)
        rec["item_count"] = len(items)
        self._save(rec)

    @staticmethod
    def public(rec: dict) -> dict:
        return {
            "id": rec["id"],
            "object": "conversation",
            "created_at": rec["created_at"],
            "metadata": rec.get("metadata") or {},
        }

    # -- conversations -------------------------------------------------------
    def check_access(self, conv_id: str, actor: str, admin: bool) -> None:
        """Raise ``ConversationNotFound`` unless ``actor`` may use this conversation."""
        with _lock:
            owner = self._load(conv_id).get("owner")
        if owner and not admin and owner != actor:
            raise ConversationNotFound(conv_id)

    def create(
        self, items: list | None = None, metadata: Any = None, owner: str = ""
    ) -> dict:
        meta = check_metadata(metadata)
        items = items or []
        if not isinstance(items, list):
            raise ConversationError(
                400, "items must be an array", "invalid_type", "items"
            )
        if len(items) > MAX_CREATE_ITEMS:
            raise ConversationError(
                400,
                f"at most {MAX_CREATE_ITEMS} items can be added at once",
                "too_many_items",
                "items",
            )
        norm = [normalize_item(i) for i in items]
        if len(norm) > self.max_items:
            raise ConversationError(
                400, "conversation item limit reached", "too_many_items", "items"
            )
        rec = {
            "id": new_id(),
            "object": "conversation",
            "created_at": int(time.time()),
            "metadata": meta,
        }
        if owner:
            rec["owner"] = owner
        with _lock:
            self._write_items(rec, norm)
        return self.public(rec)

    def get(self, conv_id: str) -> dict:
        with _lock:
            return self.public(self._load(conv_id))

    def exists(self, conv_id: str) -> bool:
        try:
            self.get(conv_id)
            return True
        except ConversationNotFound:
            return False

    def update_metadata(self, conv_id: str, metadata: Any) -> dict:
        meta = check_metadata(metadata)
        with _lock:
            rec = self._load(conv_id)
            rec["metadata"] = meta
            self._save(rec)
            return self.public(rec)

    def delete(self, conv_id: str) -> None:
        with _lock:
            path = self._path(conv_id)
            if not path.exists():
                raise ConversationNotFound(conv_id)
            path.unlink()
            self._items_path(conv_id).unlink(missing_ok=True)

    # -- items ---------------------------------------------------------------
    def check_room(self, conv_id: str, adding: int) -> None:
        """Refuse, before anything is generated, a turn the conversation has no room for."""
        with _lock:
            held = self._count(self._load(conv_id))
        if held + adding > self.max_items:
            raise ConversationError(
                400,
                f"the conversation is full ({held} of {self.max_items} items); start a new one "
                "or delete items",
                "too_many_items",
                "conversation",
            )

    def add_items(
        self,
        conv_id: str,
        items: list,
        *,
        cap: int | None = None,
        finishing_turn: bool = False,
    ) -> list[dict]:
        """Append items; ``cap`` (API: 20) bounds one call, the store limit bounds the total.
        ``finishing_turn``: the answer of a turn ``check_room`` let in is saved whole."""
        if not isinstance(items, list):
            raise ConversationError(
                400, "items must be an array", "invalid_type", "items"
            )
        if cap is not None and len(items) > cap:
            raise ConversationError(
                400,
                f"at most {cap} items can be added at once",
                "too_many_items",
                "items",
            )
        norm = [normalize_item(i) for i in items]
        with _lock:
            rec = self._load(conv_id)
            if not finishing_turn and self._count(rec) + len(norm) > self.max_items:
                raise ConversationError(
                    400,
                    f"a conversation can hold at most {self.max_items} items",
                    "too_many_items",
                    "items",
                )
            if "items" in rec:  # legacy inline layout: split it now
                self._write_items(rec, rec["items"] + norm)
            else:
                path = self._items_path(conv_id)
                cut_torn_line(path)
                size = path.stat().st_size if path.exists() else 0
                try:  # a failed append (full disk) leaves the file as it was
                    with open(path, "ab") as fh:
                        fh.write(b"".join(_line(i) for i in norm))
                        fh.flush()
                        os.fsync(fh.fileno())
                    rec["item_count"] = self._count(rec) + len(norm)
                    self._save(rec)
                except BaseException:
                    with open(path, "r+b") as fh:
                        fh.truncate(size)
                    raise
        return norm

    def all_items(self, conv_id: str) -> list[dict]:
        """Every item, oldest first (parsed fresh from disk: the caller owns the list)."""
        with _lock:
            return self._read_items(self._load(conv_id))

    def list_items(
        self,
        conv_id: str,
        *,
        limit: int = 20,
        order: str = "desc",
        after: str | None = None,
    ) -> dict:
        items = self.all_items(conv_id)
        if order == "desc":
            items.reverse()
        if after:
            for i, it in enumerate(items):
                if it["id"] == after:
                    items = items[i + 1 :]
                    break
            else:
                raise ConversationError(
                    404, f"Item '{after[:80]}' not found", "item_not_found", "after"
                )
        page = items[:limit]
        return {
            "object": "list",
            "data": page,
            "first_id": page[0]["id"] if page else None,
            "last_id": page[-1]["id"] if page else None,
            "has_more": len(items) > limit,
        }

    def get_item(self, conv_id: str, item_id: str) -> dict:
        for it in self.all_items(conv_id):
            if it["id"] == item_id:
                return it
        raise ItemNotFound(item_id)

    def delete_item(self, conv_id: str, item_id: str) -> dict:
        with _lock:
            rec = self._load(conv_id)
            items = self._read_items(rec)
            kept = [it for it in items if it["id"] != item_id]
            if len(kept) == len(items):
                raise ItemNotFound(item_id)
            self._write_items(rec, kept)
            return self.public(rec)


_store: ConversationStore | None = None


def get_store() -> ConversationStore:
    """Process-wide store; rebuilt when the configured directory changes."""
    global _store
    root = settings.get("YUNSHU_CONVERSATIONS_DIR") or str(
        Path.home() / ".yunshu" / "conversations"
    )
    root = str(Path(str(root)).expanduser())
    with _lock:
        max_items = int(settings.get("YUNSHU_CONVERSATION_MAX_ITEMS"))
        if _store is None or str(_store.root) != root:
            _store = ConversationStore(Path(root), max_items)
        else:
            _store.max_items = max_items
        return _store


def reset_store() -> None:
    global _store
    _store = None
