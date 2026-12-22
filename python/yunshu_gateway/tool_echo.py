"""The arguments of a tool call as the model wrote them, for the turn that sends it back.

Claude Code rewrites a tool call's input before echoing it: keys in schema order, an absent option filled with its
default (``"replace_all": false`` ahead of the others on ``Edit``), trailing blanks stripped from each line. The
prompt rendered from the echo then differs from the generated tokens at that call, and the cache loses everything
from there on. The call is remembered under its id and restored when the echo differs only in those ways; the model
then reads what it wrote itself.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

MAX_CALLS = 4096
MAX_CHARS = 16 * 1024 * 1024

_lock = threading.Lock()
_calls: OrderedDict[str, str] = OrderedDict()
_chars = 0


def remember(tool_id: str, arguments: str) -> None:
    """Keep the argument JSON of a call this server generated."""
    global _chars
    if len(arguments) > MAX_CHARS:
        return
    with _lock:
        _chars += len(arguments) - len(_calls.pop(tool_id, ""))
        _calls[tool_id] = arguments
        while len(_calls) > MAX_CALLS or _chars > MAX_CHARS:
            _chars -= len(_calls.popitem(last=False)[1])


def _strip_lines(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.split("\n"))


def _same(sent, echoed) -> bool:
    if type(sent) is not type(echoed):
        return False
    if isinstance(sent, str):
        return sent == echoed or _strip_lines(sent) == echoed
    return sent == echoed


def restore(tool_id: str, echoed) -> str | None:
    """The generated argument JSON for ``tool_id`` when ``echoed`` (the client's input object) says the same, else
    ``None``. Every argument the model wrote must come back; an added one must be ``false`` (a default)."""
    with _lock:
        raw = _calls.get(tool_id)
    if raw is None or not isinstance(echoed, dict):
        return None
    try:
        sent = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(sent, dict) or not sent.keys() <= echoed.keys():
        return None
    if any(echoed[k] is not False for k in echoed.keys() - sent.keys()):
        return None
    if not all(_same(value, echoed[key]) for key, value in sent.items()):
        return None
    return raw
