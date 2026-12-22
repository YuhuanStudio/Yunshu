"""Writing into files that belong to another tool.

The rules: change only our own entry and keep every other byte (comments and trailing commas
included); a file that cannot be read or parsed is left alone and reported; the write is atomic;
one backup holds what was there before the last change; a second run changes nothing.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(Exception):
    """The file was not changed; the message says why."""


# Whitespace and comments are skipped; every other token is one of the named groups.
_TOKEN = re.compile(
    r"(?P<skip>\s+|//[^\n]*|/\*.*?\*/)"
    r'|(?P<string>"(?:\\.|[^"\\\n])*")'
    r"|(?P<punct>[{}\[\]:,])"
    r'|(?P<atom>[^\s{}\[\]:,"/]+)',
    re.DOTALL,
)


@dataclass
class _Node:
    value: Any
    start: int
    end: int  # one past the last character
    members: dict[str, _Node] = field(default_factory=dict)  # objects only
    last_end: int | None = None  # end of the last member's value (objects only)
    trailing_comma: bool = False


class _Parser:
    def __init__(self, text: str):
        self.tokens: list[tuple[str, str, int, int]] = []
        pos = 0
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m or m.lastgroup is None:
                raise ValueError(f"line {text.count(chr(10), 0, pos) + 1}")
            if m.lastgroup != "skip":
                self.tokens.append((m.lastgroup, m.group(), m.start(), m.end()))
            pos = m.end()
        self.i = 0

    def next(self) -> tuple[str, str, int, int]:
        if self.i >= len(self.tokens):
            raise ValueError("unexpected end of file")
        self.i += 1
        return self.tokens[self.i - 1]

    def peek(self) -> str:
        return self.tokens[self.i][1] if self.i < len(self.tokens) else ""

    def value(self) -> _Node:
        kind, text, start, end = self.next()
        if text == "{":
            return self.object(start)
        if text == "[":
            items: list[Any] = []
            while self.peek() != "]":
                items.append(self.value().value)
                if self.peek() == ",":
                    self.next()
                elif self.peek() != "]":
                    raise ValueError("expected , or ]")
            return _Node(items, start, self.next()[3])
        if kind == "punct":
            raise ValueError(f"unexpected {text!r}")
        return _Node(json.loads(text), start, end)

    def object(self, start: int) -> _Node:
        node = _Node({}, start, start)
        while self.peek() != "}":
            kind, text, _, _ = self.next()
            if kind != "string" or self.next()[1] != ":":
                raise ValueError('expected "key": value')
            key = json.loads(text)
            child = self.value()
            node.members[key] = child
            node.value[key] = child.value
            node.last_end = child.end
            node.trailing_comma = False
            if self.peek() == ",":
                self.next()
                node.trailing_comma = True
            elif self.peek() != "}":
                raise ValueError("expected , or }")
        node.end = self.next()[3]
        return node


def parse_jsonc(text: str) -> _Node:
    """``text`` as JSON that may carry comments and trailing commas; ValueError otherwise."""
    p = _Parser(text)
    node = p.value()
    if p.i != len(p.tokens):
        raise ValueError("text after the closing brace")
    return node


def _line_indent(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    return re.match(r"[ \t]*", text[start:pos]).group()  # type: ignore[union-attr]


def _render(value: Any, indent: str) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False).replace("\n", "\n" + indent)


def set_jsonc_member(text: str, keys: tuple[str, ...], value: Any) -> str:
    """``text`` with ``keys`` set to ``value``; everything else byte for byte. ValueError when the
    file does not parse or a parent on the way is not an object. Returns ``text`` itself when the
    member already has that value."""
    if not text.strip():
        nested = value
        for k in reversed(keys):
            nested = {k: nested}
        return _render(nested, "") + "\n"
    node = parse_jsonc(text)
    for depth, key in enumerate(keys):
        if not isinstance(node.value, dict):
            where = ".".join(keys[:depth]) or "the file"
            raise ValueError(f"{where} is not an object")
        child = node.members.get(key)
        if child is None:
            break
        if depth == len(keys) - 1:
            if child.value == value:
                return text
            ind = _line_indent(text, child.start)
            return text[: child.start] + _render(value, ind) + text[child.end :]
        node = child
    for k in reversed(keys[depth + 1 :]):
        value = {k: value}
    close = node.end - 1
    close_indent = _line_indent(text, close)
    first = next(iter(node.members.values()), None)
    indent = _line_indent(text, first.start) if first else ""
    if len(indent) <= len(close_indent):
        indent = close_indent + "  "
    member = f"\n{indent}{json.dumps(keys[depth])}: {_render(value, indent)}"
    at = len(text[:close].rstrip())
    tail = text[at:close]
    if "\n" not in tail:
        tail = "\n" + close_indent
    out = text[:at] + member + tail + text[close:]
    if node.last_end is not None and not node.trailing_comma:
        out = out[: node.last_end] + "," + out[node.last_end :]
    return out


def read_text(path: Path) -> str:
    """The file's text, "" when there is none; ConfigError when it exists but cannot be read."""
    try:
        return path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc


def atomic_write(path: Path, data: bytes, mode: int) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), mode)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def backup_path(path: Path) -> Path:
    return path.with_name(path.name + ".yunshu-bak")


def replace_file(path: Path, text: str, *, private: bool = False) -> bool:
    """Write ``text`` to ``path`` (through a symlink, to the file it names), backing the old content
    up first; a failed backup aborts. ``private`` makes the file 0600 (it holds a key). Returns
    False when the content was already there."""
    old = read_text(path)
    try:
        target = path.resolve()
        exists = target.exists()
        mode = stat.S_IMODE(target.stat().st_mode) if exists else 0o644
        if private:
            mode &= 0o600
        if exists and old == text:
            os.chmod(target, mode)
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        if exists:
            atomic_write(backup_path(target), old.encode("utf-8"), mode)
        atomic_write(target, text.encode("utf-8"), mode)
    except OSError as exc:
        raise ConfigError(f"cannot write {path}: {exc}") from exc
    return True


def set_json_entry(
    path: Path, keys: tuple[str, ...], value: Any, *, private: bool = False
) -> bool:
    """Set one entry of a tool's JSON / JSONC config file, keeping the rest of it."""
    old = read_text(path)
    try:
        new = set_jsonc_member(old, keys, value)
    except (ValueError, RecursionError) as exc:
        raise ConfigError(
            f"cannot edit {path}, it is not valid JSON ({exc}). Fix the file, then try again"
        ) from exc
    return replace_file(path, new, private=private)
