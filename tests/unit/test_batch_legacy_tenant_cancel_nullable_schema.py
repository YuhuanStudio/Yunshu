"""cancel-identity stamping + json-schema nullable-number termination
+ completions sampling-param parity.

(HIGH, rescopeded to single-consumer): the auth middleware now stamps the
  single-owner identity on current_actor for every request (the multi-tenant
  TenantManager/RBAC stack has been removed). This keeps request_tracker ownership
  and engine_core dedup working in the single-consumer model.
(HIGH): a top-level nullable/union scalar number (Pydantic Optional[int] →
  oneOf:[{number},{null}] → _top_level_type is a LIST) never reached a terminable state, so
  generation ran away to max_tokens. can_terminate now accepts an all-scalar list root.
completions dropped min_tokens/ignore_eos/suppress_tokens on the non-batched +
  streaming paths (chat parity gap).
"""

from __future__ import annotations


def test_simplified_middleware_stamps_owner_identity():
    """The auth middleware stamps the caller's actor on current_actor: the owner for the
    static token / auth-disabled mode, key:<id> for a managed key (see test_key_ownership).
    This keeps request_tracker ownership / engine_core dedup working."""
    from types import SimpleNamespace

    from yunshu_engine.request_tracker import current_actor
    from yunshu_gateway.middleware import auth as auth_mw

    request = SimpleNamespace(state=SimpleNamespace())
    auth_mw._stamp_identity(request)
    assert current_actor.get() == "owner"
    assert (request.state.actor, request.state.role) == ("owner", "owner")

    key = SimpleNamespace(key_id="k1", scopes={"chat"}, kind="key")
    request = SimpleNamespace(state=SimpleNamespace())
    auth_mw._stamp_identity(request, key)
    assert current_actor.get() == "key:k1"
    assert (request.state.actor, request.state.role) == ("key:k1", "key")


def test_resolve_actor_returns_single_owner():
    # Single-consumer model: resolve_actor always returns the constant owner
    # identity (per-tenant/RBAC actor resolution removed).
    from yunshu_gateway.audit import resolve_actor

    class _T:
        name = "acme"
        tenant_id = "tn-123"

    class _State:
        rbac_key = None
        tenant = _T()

    class _Req:
        state = _State()

    assert resolve_actor(_Req()) == "owner"


def test_nullable_number_terminates_but_nested_does_not():
    from yunshu_engine.json_schema import JsonSchemaConstraint

    def can_term(schema, s):
        c = JsonSchemaConstraint(schema)
        c._process_text(s)
        return c.can_terminate()

    # top-level scalar + nullable union → terminable after a complete number
    assert can_term({"type": "number"}, "42") is True
    assert can_term({"anyOf": [{"type": "number"}, {"type": "null"}]}, "7") is True
    assert can_term({"type": "integer"}, "13") is True
    # nested number (object/array) must NOT stop before the container closes
    assert (
        can_term(
            {
                "type": "object",
                "properties": {"a": {"type": "number"}},
                "required": ["a"],
            },
            '{"a": 5',
        )
        is False
    )
    # a mixed root union (object|number) must stay conservative in the object branch
    assert (
        can_term(
            {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {"a": {"type": "number"}},
                        "required": ["a"],
                    },
                    {"type": "number"},
                ]
            },
            '{"a": 5',
        )
        is False
    )
    # string root unaffected
    assert can_term({"type": "string"}, '"hi') is False


def test_completions_passes_sampling_params_all_paths(monkeypatch):
    # min_tokens/ignore_eos/suppress_tokens reach the engine in both modes (the non-stream body folds the stream)
    from tests.support.wire_harness import Script, install

    client, eng = install(monkeypatch, Script())
    for stream in (False, True):
        r = client.post(
            "/v1/completions",
            json={
                "model": "m",
                "prompt": "hi",
                "max_tokens": 4,
                "stream": stream,
                "min_tokens": 3,
                "ignore_eos": True,
                "suppress_tokens": [5],
            },
        )
        assert r.status_code == 200
        call = eng.calls[-1]
        assert call["kind"] == "generate_stream"
        assert call["min_tokens"] == 3 and call["ignore_eos"] is True
        assert call["suppress_tokens"] == [5]
