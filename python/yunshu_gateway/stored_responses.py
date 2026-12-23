"""The in-memory store behind ``store: true`` Responses (GET / DELETE / cancel / previous_response_id).

Bounded LRU (1024 entries and ``YUNSHU_RESPONSES_STORE_MAX_BYTES``), not persisted across restarts. Lives outside ``routers.responses`` so the server-tool loop,
the WebSocket transport and the context builder read it without importing a router.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from typing import cast

from yunshu_engine import settings

from .auth_guard import is_admin, resolve_owner
from .memory_ledger import register_host_structure

RESPONSE_STORE_MAX = 1024
_response_store: OrderedDict[str, dict] = OrderedDict()
_sizes: dict[str, int] = {}
_total_bytes = 0
_evicted_by_bytes = 0
_response_store_lock = threading.Lock()
_RUNNING = ("queued", "in_progress")


def _max_bytes() -> int:
    return int(settings.get("YUNSHU_RESPONSES_STORE_MAX_BYTES") or 0)


def _probe() -> dict:
    cap = _max_bytes()
    return {
        "entries": len(_response_store),
        "max_entries": RESPONSE_STORE_MAX,
        "bytes": _total_bytes,
        "max_bytes": cap or None,
        "evicted_by_bytes": _evicted_by_bytes,
    }


register_host_structure("stored_responses", _probe)


def _payload_bytes(payload: dict) -> int:
    try:
        return len(
            json.dumps(
                payload, default=str, ensure_ascii=False, separators=(",", ":")
            ).encode()
        )
    except (TypeError, ValueError):
        return 0


def _drop(response_id: str) -> None:
    global _total_bytes
    _total_bytes -= _sizes.pop(response_id, 0)


def _evict_oldest_idle(keep: str) -> bool:
    """Drop the least recently used response that is not running; False if every one is."""
    for rid, payload in _response_store.items():
        if rid == keep or payload.get("status") in _RUNNING:
            continue
        _drop(rid)
        del _response_store[rid]
        return True
    return False


def store_response(response_id: str, payload: dict) -> None:
    """Insert/refresh a stored response; evict least recently used ones past the entry and byte caps.

    The newest response always stays, even when it alone is above the byte cap, and a queued /
    in_progress one is never evicted (its payload is the only record while it generates)."""
    global _total_bytes, _evicted_by_bytes
    size = _payload_bytes(payload)
    cap = _max_bytes()
    with _response_store_lock:
        before = _response_store.get(response_id)
        if (
            before is not None
            and before.get("status") == "cancelled"
            and payload.get("status") != "cancelled"
        ):
            return  # a cancel is final: the generation ending later does not overwrite it
        _drop(response_id)
        _response_store[response_id] = payload
        _response_store.move_to_end(response_id)
        _sizes[response_id] = size
        _total_bytes += size
        while len(_response_store) > RESPONSE_STORE_MAX and _evict_oldest_idle(
            response_id
        ):
            pass
        while (
            cap
            and _total_bytes > cap
            and len(_response_store) > 1
            and _evict_oldest_idle(response_id)
        ):
            _evicted_by_bytes += 1


def get_stored_response(response_id: str) -> dict | None:
    with _response_store_lock:
        payload = _response_store.get(response_id)
        if payload is not None:
            _response_store.move_to_end(response_id)
        return payload


def delete_stored_response(response_id: str) -> bool:
    """Remove a stored response. Returns True if it existed."""
    with _response_store_lock:
        _drop(response_id)
        return _response_store.pop(response_id, None) is not None


def clear_stored_responses() -> None:
    global _total_bytes
    with _response_store_lock:
        _response_store.clear()
        _sizes.clear()
        _total_bytes = 0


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
    return cast(bool, owner == resolve_owner(request))
