"""The normalized agent event vocabulary every harness adapter speaks.

An adapter turns whatever its harness emits (opencode's SSE, Codex's JSON lines, pi's RPC, an ACP agent's updates) into these
dicts; the console stores them in order and streams them to every device watching the session. Nothing downstream
knows which harness produced an event.

``type`` is one of:

``text`` / ``reasoning``  ``{id, delta}``  streamed text of one message part (ids are stable per part)
``tool``                  ``{id, name, title, status, input, output, diff, file}``  status ``running | done | error``;
                          sent again with the same ``id`` as the call progresses; ``diff`` is a unified diff of a file edit
``approval``              ``{id, tool, kind, title, detail, diff, file, options}``  ``tool`` is the id of the tool call it is for, when the harness says  ``kind`` ``edit | shell | other``; the harness is
                          blocked until ``answer`` is called with ``options`` one of ``once | always | reject``
``approval_done``         ``{id, decision}``  the request was answered (by anyone, or by the harness)
``status``                ``{state}``  ``starting | running | waiting_approval | idle | cancelled | error | closed``
``media``                 ``{items}``  pictures, sound, resources and links in the reply (``adapters/media.py``); a ``tool``
                          or ``approval`` event may carry the same list as ``media``
``usage``                 ``{input, output, reasoning}``  token counts of the finished step
``error``                 ``{message}``
"""

from __future__ import annotations

from typing import Any

TEXT = "text"
REASONING = "reasoning"
TOOL = "tool"
APPROVAL = "approval"
APPROVAL_DONE = "approval_done"
STATUS = "status"
USAGE = "usage"
ERROR = "error"
MEDIA = "media"

STATES = (
    "starting",
    "running",
    "waiting_approval",
    "idle",
    "cancelled",
    "error",
    "closed",
)
DECISIONS = ("once", "always", "reject")
KINDS = ("edit", "shell", "other")


def event(type_: str, /, **fields: Any) -> dict[str, Any]:
    return {"type": type_, **{k: v for k, v in fields.items() if v is not None}}


def text(part_id: str, delta: str) -> dict[str, Any]:
    return event(TEXT, id=part_id, delta=delta)


def reasoning(part_id: str, delta: str) -> dict[str, Any]:
    return event(REASONING, id=part_id, delta=delta)


def status(state: str) -> dict[str, Any]:
    assert state in STATES, state
    return event(STATUS, state=state)


def error(message: str) -> dict[str, Any]:
    return event(ERROR, message=message)
