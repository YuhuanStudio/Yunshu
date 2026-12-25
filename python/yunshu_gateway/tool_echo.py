"""The arguments of a tool call as the model wrote them, for the turn that sends it back.

Claude Code rewrites a tool call's input before echoing it: keys in schema order, an absent option filled with its
default (``"replace_all": false`` ahead of the others on ``Edit``), trailing blanks stripped from each line of a file
tool's text. The
prompt rendered from the echo then differs from the generated tokens at that call, and the cache loses everything
from there on. The call is remembered under its id and restored when the echo differs only in those ways; the model
then reads what it wrote itself.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

from yunshu_engine.request_tracker import may_keep

MAX_CALLS = 4096
MAX_CHARS = 16 * 1024 * 1024
# the measured rewrites of Claude Code, per tool: nothing else is read as "the same call"
FILE_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
TEXT_ARGUMENTS = ("old_string", "new_string", "content", "new_source")
ADDED_DEFAULTS = {"Edit": {"replace_all": False}}

_lock = threading.Lock()
_calls: OrderedDict[str, tuple[str, str]] = OrderedDict()
_chars = 0


def remember(tool_id: str, name: str, arguments: str) -> None:
    """Keep the argument JSON of a call this server generated."""
    global _chars
    if len(arguments) > MAX_CHARS or not may_keep():
        return
    with _lock:
        _chars += len(arguments) - len(_calls.pop(tool_id, ("", ""))[1])
        _calls[tool_id] = (name, arguments)
        while len(_calls) > MAX_CALLS or _chars > MAX_CHARS:
            _chars -= len(_calls.popitem(last=False)[1][1])


def _strip_blanks(text: str) -> str:
    """Trailing blanks and tabs of each line; a carriage return stays."""
    return "\n".join(line.rstrip(" \t") for line in text.split("\n"))


def _exact(value) -> str:
    """One spelling per JSON value: ``1``, ``1.0`` and ``true`` differ, key order does not."""
    return json.dumps(value, sort_keys=True)


def _once(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("an argument name stands twice")
    return dict(pairs)


def restore(tool_id: str, name: str, echoed) -> str | None:
    """The generated argument JSON for ``tool_id`` when ``echoed`` (the client's input object for the tool ``name``)
    says the same, else ``None``. Every argument the model wrote must come back with the same value, except the
    rewrites of ``TEXT_ARGUMENTS`` and ``ADDED_DEFAULTS``."""
    with _lock:
        record = _calls.get(tool_id)
    if record is None or record[0] != name or not isinstance(echoed, dict):
        return None
    raw = record[1]
    try:
        sent = json.loads(raw, object_pairs_hook=_once)
    except ValueError:
        return None
    if not isinstance(sent, dict) or not sent.keys() <= echoed.keys():
        return None
    defaults = ADDED_DEFAULTS.get(name, {})
    for key in echoed.keys() - sent.keys():
        if key not in defaults or _exact(echoed[key]) != _exact(defaults[key]):
            return None
    for key, value in sent.items():
        back = echoed[key]
        if _exact(value) == _exact(back):
            continue
        if not (
            name in FILE_TOOLS
            and key in TEXT_ARGUMENTS
            and isinstance(value, str)
            and _strip_blanks(value) == back
        ):
            return None
    return raw
