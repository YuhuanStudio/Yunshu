"""Responses cancel-during-queued, Gemma-4 system turn boundary, explicit
cache per-owner eviction.

(HIGH): a cancel for a BACKGROUND Responses generation arriving during the `queued`
  window (before _runner registered with the request tracker) was silently dropped — the
  request ran to completion. Persist a cancel marker + have _runner bail before generating.
the Gemma-4 adapter left prev_role unchanged after a system message, so
  [user, system, user] merged the two user turns into one (silent structure loss).
the explicit context cache enforced max_entries GLOBALLY, so one tenant could evict
  another tenant's still-valid handles. Enforce the cap per-owner.
"""

from __future__ import annotations

import inspect


def test_cancel_persists_and_runner_bails():
    from yunshu_gateway.routers import responses

    from yunshu_gateway.wire import responses_dialect

    src = inspect.getsource(responses)
    # cancel endpoint persists status=cancelled when the tracker had no entry
    dialect = inspect.getsource(responses_dialect.cancel_reply)
    assert 'stored.get("status") in ("queued", "in_progress")' in dialect
    assert '_cancel_payload["status"] = "cancelled"' in dialect
    # the background generation bails on a persisted cancel before generating
    runner_region = src[
        src.index("async def _generate") : src.index("async def _generate") + 900
    ]
    assert 'cur.get("status") == "cancelled"' in runner_region
    assert "return" in runner_region


def test_gemma4_system_is_turn_boundary():
    from yunshu_engine.arch.generic.message_adapters import Gemma4MessageAdapter

    out = Gemma4MessageAdapter().adapt(
        [
            {"role": "user", "content": "first"},
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "second"},
        ]
    )
    roles = [m["role"] for m in out]
    assert roles.count("user") == 2, f"user turns merged across system: {roles}"
    # the second user turn is its own message, not concatenated into the first
    assert any(m["content"] == "second" for m in out)
