"""The in-memory store behind ``store: true`` Responses (GET / DELETE / cancel / previous_response_id).

Bounded LRU, not persisted across restarts. Lives outside ``routers.responses`` so the server-tool loop,
the WebSocket transport and the context builder read it without importing a router.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

from .auth_guard import is_admin, resolve_owner
from .memory_ledger import register_host_structure

RESPONSE_STORE_MAX = 1024
_response_store: OrderedDict[str, dict] = OrderedDict()
_response_store_lock = threading.Lock()


def _probe() -> dict:
    return {"entries": len(_response_store), "max_entries": RESPONSE_STORE_MAX, "bytes": None, "max_bytes": None}


register_host_structure("stored_responses", _probe)


def store_response(response_id: str, payload: dict) -> None:
    """Insert/refresh a stored response (LRU evict to keep below the cap)."""
    with _response_store_lock:
        _response_store[response_id] = payload
        _response_store.move_to_end(response_id)
        while len(_response_store) > RESPONSE_STORE_MAX:
            _response_store.popitem(last=False)


def get_stored_response(response_id: str) -> dict | None:
    with _response_store_lock:
        payload = _response_store.get(response_id)
        if payload is not None:
            _response_store.move_to_end(response_id)
        return payload


def delete_stored_response(response_id: str) -> bool:
    """Remove a stored response. Returns True if it existed."""
    with _response_store_lock:
        return _response_store.pop(response_id, None) is not None


def clear_stored_responses() -> None:
    with _response_store_lock:
        _response_store.clear()


def owns_stored(request, payload: dict) -> bool:
    """True if the caller may read/cancel this stored response.

    Unowned (legacy) entries stay readable to avoid breaking older
    stores; admins bypass. Access by a different key to an owned entry is denied.
    """
    owner = payload.get("_owner")
    if not owner:
        return True
    if is_admin(request):
        return True
    return owner == resolve_owner(request)
