"""Conversation state and the slash commands of ``yunshu chat``.

Commands are plain functions of ``(session, argument)`` returning what to print (or an action for the REPL),
so they are tested without a terminal. Saved chats are JSON files under the Yunshu data directory."""

from __future__ import annotations

import base64
import json
import mimetypes
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yunshu_engine import paths


def data_dir() -> Path:
    """Where chat history and saved chats live: ``~/.yunshu/chat`` (HOME decides, so tests isolate it)."""
    return paths.home() / "chat"


def history_file() -> Path:
    return data_dir() / "history"


@dataclass
class Session:
    model: str
    url: str
    system: str | None = None
    temperature: float = 0.7
    max_tokens: int = 2048
    thinking: bool = False
    stream: bool = True
    show_reasoning: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    pending_images: list[str] = field(
        default_factory=list
    )  # data URLs for the next user message
    pending_calls: list[Any] = field(
        default_factory=list
    )  # tool calls awaiting a /result
    last_stats: dict[str, Any] = field(default_factory=dict)
    last_turn_info: dict[str, Any] = field(default_factory=dict)
    totals: dict[str, float] = field(
        default_factory=lambda: {
            "turns": 0,
            "out": 0,
            "in": 0,
            "cached": 0,
            "decode_s": 0.0,
        }
    )
    models_cache: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.system:
            self.set_system(self.system)

    # -- conversation ----------------------------------------------------
    def set_system(self, text: str | None) -> None:
        self.messages[:] = [m for m in self.messages if m["role"] != "system"]
        self.system = text or None
        if text:
            self.messages.insert(0, {"role": "system", "content": text})

    def clear(self) -> None:
        self.messages[:] = [m for m in self.messages if m["role"] == "system"]
        self.pending_images.clear()
        self.pending_calls.clear()

    def add_user(self, text: str) -> None:
        if self.pending_images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
            parts += [
                {"type": "image_url", "image_url": {"url": u}}
                for u in self.pending_images
            ]
            self.messages.append({"role": "user", "content": parts})
            self.pending_images.clear()
        else:
            self.messages.append({"role": "user", "content": text})

    def drop_unanswered_user(self) -> str:
        """Take back a question the server could not answer; returns its text for the input line."""
        if not self.messages or self.messages[-1]["role"] != "user":
            return ""
        content = self.messages.pop()["content"]
        return content if isinstance(content, str) else str(content[0].get("text", ""))

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            # Sent either way: a template that thinks by default ignores a missing switch.
            "enable_thinking": self.thinking,
        }
        if self.tools:
            body["tools"] = self.tools
        return body

    def record_turn(self, turn: Any) -> None:
        """Add the answer to the conversation and fold its stats into the session totals."""
        msg: dict[str, Any] = {"role": "assistant", "content": turn.content or None}
        if turn.tool_calls:
            msg["tool_calls"] = [c.as_message() for c in turn.tool_calls]
            self.pending_calls = list(turn.tool_calls)
        if turn.content or turn.tool_calls:
            self.messages.append(msg)
        stats = dict(turn.stats)
        usage = turn.usage or {}
        stats.setdefault("completion_tokens", usage.get("completion_tokens"))
        stats.setdefault("prompt_tokens", usage.get("prompt_tokens"))
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        stats.setdefault("cached_tokens", cached)
        self.last_stats = stats
        self.totals["turns"] += 1
        self.totals["out"] += stats.get("completion_tokens") or 0
        self.totals["in"] += stats.get("prompt_tokens") or 0
        self.totals["cached"] += stats.get("cached_tokens") or 0
        tps, out = stats.get("decode_tps"), stats.get("completion_tokens")
        if tps and out:
            self.totals["decode_s"] += out / tps


def image_data_url(path: str) -> str:
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"no such file: {path}")
    mime = mimetypes.guess_type(p.name)[0] or ""
    if not mime.startswith("image/"):
        raise ValueError(f"not an image: {path}")
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"


def save_chat(session: Session, name: str | None) -> Path:
    path = (
        Path(name).expanduser()
        if name
        else data_dir() / "saved" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    )
    if not path.suffix:
        path = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"version": 1, "model": session.model, "messages": session.messages},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def load_chat(session: Session, name: str) -> int:
    path = Path(name).expanduser()
    if not path.is_file() and not path.suffix:
        path = path.with_suffix(".json")
    if not path.is_file() and (data_dir() / "saved" / path.name).is_file():
        path = data_dir() / "saved" / path.name
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        msgs = doc["messages"]
        if not isinstance(msgs, list) or not all(
            isinstance(m, dict) and "role" in m for m in msgs
        ):
            raise ValueError("messages must be a list of {role, content}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot load {name}: {exc}") from exc
    session.messages[:] = msgs
    sys_msgs = [m for m in msgs if m["role"] == "system"]
    session.system = sys_msgs[0].get("content") if sys_msgs else None
    session.pending_calls.clear()
    return len([m for m in msgs if m["role"] != "system"])


def list_saved() -> list[Path]:
    return sorted((data_dir() / "saved").glob("*.json"))
