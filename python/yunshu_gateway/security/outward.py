"""With no token and no key, a caller from the network is not the person at this Mac.

It may use the models. It is not the local user (its stored objects are its own), and it may not spend what the
operator pays for or reach out from this machine: paid web search, code execution, MCP servers.
``YUNSHU_OPEN_LAN_TOOLS`` allows those. Calls this server makes on a caller's behalf carry ``HEADER``, which only
ever takes rights away and so needs no proof.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from yunshu_engine import settings

HEADER = "x-yunshu-lan"
ACTOR = "lan"
# the peer of an in-process call: no address, so only HEADER says on whose behalf it is made
IN_PROCESS = ("in-process", 0)
REFUSED = (
    "This tool is not available from another machine while no key is configured. Use an API key, or set "
    "YUNSHU_OPEN_LAN_TOOLS=1 on the server."
)
_LAN: ContextVar[bool] = ContextVar("yunshu_lan_caller", default=False)


def lan_in_open_mode(conn: Any) -> bool:
    """``conn`` (a request or WebSocket) comes from the network and nothing is configured to identify it."""
    if settings.get_bool("YUNSHU_AUTH_DISABLED") or settings.get("YUNSHU_AUTH_TOKEN"):
        return False
    from ..local_operator import remote_caller
    from . import key_store

    if key_store.get_store().has_keys():
        return False
    return HEADER in conn.headers or remote_caller(conn)


def mark(lan: bool) -> None:
    _LAN.set(lan)


def is_lan() -> bool:
    return _LAN.get()


def outward_allowed() -> bool:
    return not _LAN.get() or settings.get_bool("YUNSHU_OPEN_LAN_TOOLS")


def forward_headers() -> dict[str, str]:
    return {HEADER: "1"} if _LAN.get() else {}
