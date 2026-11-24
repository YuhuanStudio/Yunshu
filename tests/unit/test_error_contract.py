"""error-contract consistency fixes.

the legacy-tenant auth error formatter mapped any non-401 Anthropic-path status to
  invalid_request_error, so a 429 rate-limit denial on /v1/messages returned
  invalid_request_error instead of Anthropic's mandated rate_limit_error (403→permission_error
  likewise).
logit_bias finite/range validation raised 422 on the Responses + Anthropic routers but
  400 on chat — OpenAI returns 400 for invalid params (SDKs treat 422 as a distinct
  UnprocessableEntityError). Unified to 400.
"""

from __future__ import annotations

import inspect


def test_anthropic_error_type_map():
    from yunshu_gateway.middleware import auth as auth_mw

    src = inspect.getsource(auth_mw._ErrorFormatter.auth_error)
    assert '429: "rate_limit_error"' in src
    assert '403: "permission_error"' in src
    assert '401: "authentication_error"' in src


def test_logit_bias_uses_400_not_422(monkeypatch):
    """A NaN / out-of-range bias is a 400 on Responses and Messages, stream or not, and is the same
    text everywhere."""
    from tests.support.wire_harness import Script, install

    client, eng = install(monkeypatch, Script())
    bad = {"50256": 500}
    msgs = [
        client.post(
            "/v1/responses",
            json={"model": "m", "input": "hi", "stream": s, "logit_bias": bad},
        )
        for s in (False, True)
    ] + [
        client.post(
            "/v1/messages",
            json={
                "model": "m",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": s,
                "logit_bias": bad,
            },
        )
        for s in (False, True)
    ]
    assert [r.status_code for r in msgs] == [400, 400, 400, 400]
    assert all("between -100 and 100" in r.text for r in msgs)
    assert eng.calls == []
