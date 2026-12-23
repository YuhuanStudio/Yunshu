"""Realtime API WebSocket endpoint: authenticates the upgrade, binds the session's key / model / engine and runs a
:class:`~yunshu_gateway.realtime.session.RealtimeSession` (the session itself lives in the realtime package)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, WebSocket

from yunshu_engine import settings

from .. import auth_guard
from ..audit import resolve_actor
from ..realtime import client_secrets, events, wire_ga
from ..realtime.session import RealtimeSession
from ..security import outward

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)

router = APIRouter(tags=["realtime"])


# ── WebSocket endpoint ──


class SessionBindError(Exception):
    """The session's model cannot be served: ``error`` is the realtime error body, ``status`` the HTTP status
    (WebRTC), ``close_code`` the WebSocket close code."""

    def __init__(self, error: dict, *, status: int, close_code: int):
        super().__init__(error.get("message"))
        self.error, self.status, self.close_code = error, status, close_code


class SessionBinding:
    """Who a realtime session runs as and on what, resolved once for a WebSocket upgrade or a WebRTC call."""

    def __init__(self, *, key_id, kind, secret, model, engine, admin=False):
        self.admin = admin
        self.key_id, self.kind, self.secret = key_id, kind, secret
        self.model, self.engine = model, engine

    def apply(self, session: RealtimeSession) -> None:
        session._key_id = self.key_id
        # whose stored files (saved voices) this session may use, as an HTTP request of the same key would
        if self.key_id:
            owner = f"key:{self.key_id}"
        else:
            owner = outward.ACTOR if outward.is_lan() else resolve_actor(None)
        session._access = (owner, self.admin)
        if self.kind is not None:
            session._secret_kind = self.kind
        if self.secret is not None:
            session.session.update(
                {k: v for k, v in self.secret.config.items() if k != "model"}
            )
            session.session.id = self.secret.session_id
        if self.model:
            session.session.model = self.model
            # Keep the resolved alias as well as the requested session name.
            session._initial_engine = self.engine
            session._initial_model = self.model


async def resolve_binding(
    registry: EngineRegistry, *, principal, secret, model, intent
) -> SessionBinding:
    """Key identity (for per-key quotas), session kind, and the model engine (loaded on demand) of a new session."""
    key_id = (
        principal.key_id
        if secret is None and principal is not None
        else getattr(secret, "key_id", None)
    )
    kind = None
    if secret is None and intent == "transcription":
        kind = "transcription"
    if secret is not None:
        kind = secret.kind
        model = model or secret.config.get("model")
    engine = None
    if model:
        try:
            engine = registry.get_engine()
            # Single-model HTTP routes accept the loaded model under any client name.
            if engine is None or not engine.is_loaded:
                engine = await registry.get_engine_for_model(model)
        except KeyError:
            raise SessionBindError(
                {
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                    "message": f"Model '{model}' not found",
                    "param": "model",
                },
                status=404,
                close_code=1008,
            ) from None
        except Exception:
            logger.exception("Realtime model load failed for %s", model)
            raise SessionBindError(
                {
                    "type": "server_error",
                    "code": "model_load_failed",
                    "message": f"Model '{model}' failed to load",
                    "param": "model",
                },
                status=500,
                close_code=1011,
            ) from None
    admin = secret is None and "admin" in getattr(principal, "scopes", ())
    return SessionBinding(
        key_id=key_id,
        kind=kind,
        secret=secret,
        model=model,
        engine=engine,
        admin=admin,
    )


@router.websocket("/v1/realtime")
@router.websocket("/realtime")
async def realtime_endpoint(ws: WebSocket):
    """OpenAI Realtime API WebSocket endpoint.

    ``/v1/realtime`` speaks the GA schema (what ``openai`` SDK ``client.realtime``
    sends: no beta header) and the beta schema when ``OpenAI-Beta: realtime=v1``
    is present; the legacy ``/realtime`` path is always beta. ``?model=`` picks
    the session model. Origin and bearer checks run *before* the upgrade, so a
    rejected client sees an HTTP 403 handshake failure like on api.openai.com.
    """
    registry = ws.app.state.registry
    outward.mark(outward.lan_in_open_mode(ws))  # the auth layer does not see sockets
    if not auth_guard.ws_origin_allowed(ws):
        await ws.close(code=1008)
        return

    from yunshu_gateway.security import key_store

    auth_token = settings.get("YUNSHU_AUTH_TOKEN")
    secret = None
    principal = None
    if (auth_token or key_store.get_store().has_keys()) and not settings.get_bool(
        "YUNSHU_AUTH_DISABLED"
    ):
        token = auth_guard.ws_credential(ws)
        # A static token or an API key with inference rights, else an ephemeral realtime secret.
        principal = key_store.principal_for(token, auth_token)
        if principal is None or not ({"infer", "admin"} & principal.scopes):
            secret = client_secrets.lookup(token)
            if secret is None:
                await ws.close(code=1008)
                return

    await ws.accept(subprotocol=auth_guard.ws_accept_subprotocol(ws, "realtime"))

    legacy = ws.scope.get("path", "").rstrip("/") == "/realtime"
    dialect = "beta" if legacy or wire_ga.wants_beta(ws.headers) else "ga"
    session = RealtimeSession(ws, registry, dialect=dialect)
    if secret is None:
        # An ephemeral secret presented where no static token is configured still applies its session.
        h = auth_guard.ws_credential(ws)
        secret = client_secrets.lookup(h)
    try:
        binding = await resolve_binding(
            registry,
            principal=principal,
            secret=secret,
            model=ws.query_params.get("model"),
            intent=ws.query_params.get("intent"),
        )
    except SessionBindError as exc:
        await ws.send_json(events._event("error", error=exc.error))
        await ws.close(code=exc.close_code)
        return
    binding.apply(session)
    await session.run()
