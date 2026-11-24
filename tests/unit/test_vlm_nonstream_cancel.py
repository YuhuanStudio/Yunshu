"""The non-streaming chat body (n=1 and n>1) is cancellable: it registers with the request tracker under its
completion id, every choice's engine call carries the same cancel event, and the entry is gone afterwards
(POST /v1/cancel and a client disconnect stop an in-flight generation)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine
from tests.support.gateway_registry import set_engine
from yunshu_engine.request import RequestOutput


@pytest.mark.parametrize("n", [1, 2])
def test_every_choice_carries_the_registered_cancel_event(n, monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    from yunshu_engine.request_tracker import get_request_tracker

    engine = loaded_engine("m")
    seen: list[object] = []
    registered: list[str] = []

    async def stream(**kw):
        seen.append(kw.get("cancel_event"))
        registered.extend([g.request_id for g in get_request_tracker().all_active()])
        yield RequestOutput(
            request_id="t", new_text="a", completion_tokens=1, prompt_tokens=2
        )
        yield RequestOutput(
            request_id="t", finished=True, finish_reason="stop", completion_tokens=1
        )

    engine.generate_stream = stream  # type: ignore[method-assign]
    set_engine(engine)
    try:
        from yunshu_gateway.main import create_app

        r = TestClient(create_app()).post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "n": n,
                "messages": [{"role": "user", "content": "q"}],
            },
        )
    finally:
        set_engine(None)
    assert r.status_code == 200
    assert len(seen) == n and seen[0] is not None
    assert all(ev is seen[0] for ev in seen)
    assert any(i.startswith("chatcmpl-") for i in registered)
    assert not any(
        i.startswith("chatcmpl-")
        for i in [g.request_id for g in get_request_tracker().all_active()]
    )
