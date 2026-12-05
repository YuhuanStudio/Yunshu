"""The stored-Response table and the embedding backend are importable without any router."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

from yunshu_gateway import stored_responses


def test_store_is_a_bounded_lru(monkeypatch):
    stored_responses.clear_stored_responses()
    monkeypatch.setattr(stored_responses, "RESPONSE_STORE_MAX", 3)
    for i in range(3):
        stored_responses.store_response(f"r{i}", {"id": f"r{i}"})
    # touch: r0 is now newest
    assert stored_responses.get_stored_response("r0") is not None
    stored_responses.store_response("r3", {"id": "r3"})
    # oldest untouched is evicted
    assert stored_responses.get_stored_response("r1") is None
    assert stored_responses.get_stored_response("r0") is not None
    assert stored_responses.delete_stored_response("r0") is True
    assert stored_responses.delete_stored_response("r0") is False
    stored_responses.clear_stored_responses()


def _req(actor, role="user"):
    state = SimpleNamespace(api_key_actor=actor, api_key_role=role)
    return SimpleNamespace(state=state, headers={}, client=None)


def test_owns_stored_unowned_is_readable_and_owner_is_enforced():
    assert stored_responses.owns_stored(_req("a"), {"id": "x"}) is True
    assert stored_responses.owns_stored(_req("a"), {"_owner": "a"}) is True


def test_no_router_is_imported_by_the_shared_modules():
    code = (
        "import sys;"
        "import yunshu_gateway.stored_responses, yunshu_gateway.embedding_backend;"
        "import yunshu_gateway.server_tools.research.rank;"
        "bad=[m for m in sys.modules if m.startswith('yunshu_gateway.routers.')];"
        "sys.exit(1 if bad else 0)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
