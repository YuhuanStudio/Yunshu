"""Realtime conversation items and the conversation list."""

from __future__ import annotations

import logging

from .session_config import _max_conversation_items

logger = logging.getLogger(__name__)


# ── Conversation model ──


class ConversationItem:
    """A single item in a realtime conversation."""

    def __init__(
        self,
        item_id: str,
        item_type: str,
        role: str | None = None,
        content: list[dict] | None = None,
        call_id: str | None = None,
        name: str | None = None,
        arguments: str | None = None,
        output: str | None = None,
    ):
        self.item_id = item_id
        self.item_type = item_type
        self.role = role
        self.content = content or []
        self.status = "incomplete"
        # function-call fields so tool calls + tool RESULTS survive in history.
        # function_call: name/arguments/call_id; function_call_output: call_id/output.
        self.call_id = call_id
        self.name = name
        self.arguments = arguments
        self.output = output
        # the turn's own audio (WAV) for a model that hears it; never sent back to the client
        self.wav: bytes | None = None
        self.heard = False

    def to_dict(self) -> dict:
        d: dict = {"id": self.item_id, "type": self.item_type, "status": self.status}
        if self.role:
            d["role"] = self.role
        if self.content:
            d["content"] = self.content
        if self.call_id:
            d["call_id"] = self.call_id
        if self.name:
            d["name"] = self.name
        if self.arguments is not None:
            d["arguments"] = self.arguments
        if self.output is not None:
            d["output"] = self.output
        return d


class Conversation:
    """Tracks items in a single realtime conversation."""

    def __init__(self, conversation_id: str):
        self.conversation_id = conversation_id
        self.items: list[ConversationItem] = []

    def add_item(
        self, item: ConversationItem, previous_item_id: str | None = None
    ) -> None:
        # honor previous_item_id — insert AFTER the referenced item so
        # out-of-order client inserts land in the right chronological position
        # (the OpenAI Realtime spec semantics). Falls back to append when the ref
        # is missing/None.
        if previous_item_id:
            for idx, it in enumerate(self.items):
                if it.item_id == previous_item_id:
                    self.items.insert(idx + 1, item)
                    self._trim()
                    return
        self.items.append(item)
        self._trim()

    def _trim(self) -> None:
        # bound history to the most recent N items (FIFO eviction of the oldest)
        # so a conversation.item.create flood / long session can't grow memory or prompt
        # cost without limit. Mirrors the audio-buffer cap.
        _cap = _max_conversation_items()
        if len(self.items) > _cap:
            del self.items[: len(self.items) - _cap]

    def has_item(self, item_id: str) -> bool:
        return any(i.item_id == item_id for i in self.items)

    def get_item(self, item_id: str) -> ConversationItem | None:
        return next((i for i in self.items if i.item_id == item_id), None)
