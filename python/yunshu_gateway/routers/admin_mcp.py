"""Admin-only management of configured MCP servers and restart-safe browser sign-ins.

Credential material is accepted only on writes and never returned. The one sign-in link is returned by start;
callbacks arrive in a request body, so neither codes nor callback addresses enter a request URL.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException, Request

from yunshu_engine import settings
from yunshu_engine.mcp_client import MCPClientManager, MCPServerConfig
from yunshu_engine.mcp_config import (
    ConfigError,
    credential_state,
    read_entry,
    write_server,
)
from yunshu_engine.mcp_oauth import (
    AuthSettings,
    SignIn,
    SignInError,
    TokenStore,
    sign_out,
)
from yunshu_engine.netguard import UrlNotAllowedError, origin_of

from ..auth_guard import check_permission, is_admin
from ..local_operator import cross_origin_write

router = APIRouter(prefix="/yunshu/mcp/servers", tags=["yunshu-admin"])


def _admin(request: Request) -> None:
    check_permission(request, "admin")
    if not is_admin(request):
        raise HTTPException(403, "MCP server management needs an admin key.")
    if request.method not in ("GET", "HEAD"):
        if cross_origin_write(request) or request.headers.get("forwarded"):
            raise HTTPException(
                403, "MCP management writes must come from the console's own origin."
            )


async def _body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > 65536:
        raise HTTPException(413, "The MCP management request is too large.")
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        raise HTTPException(400, "The request must be a JSON object.") from None
    if not isinstance(body, dict):
        raise HTTPException(400, "The request must be a JSON object.")
    return body


async def _manager(request: Request) -> MCPClientManager:
    manager = getattr(request.app.state, "mcp_client", None)
    if manager is None:
        manager = MCPClientManager()
        manager.start()
        request.app.state.mcp_client = manager
    try:
        await manager.reload()
    except (OSError, ValueError):
        raise HTTPException(
            409, "The MCP configuration is not readable JSON; repair it on the host."
        ) from None
    return manager


def _server(manager: MCPClientManager, name: str) -> MCPServerConfig:
    handle = manager.server(name)
    if handle is None:
        raise HTTPException(404, "No MCP server has this name.")
    return handle.config


def _execution(config: MCPServerConfig) -> None:
    if config.transport == "stdio" and not settings.get_bool(
        "YUNSHU_ADMIN_WRITE_EXEC_SETTINGS"
    ):
        raise HTTPException(
            403,
            "A stdio server needs YUNSHU_ADMIN_WRITE_EXEC_SETTINGS=true on the host.",
        )


def _shown_url(url: str) -> str:
    """The address without what may carry a secret: user, password, query and fragment."""
    parts = urlsplit(url)
    host = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _row(manager: MCPClientManager, name: str) -> dict:
    config = _server(manager, name)
    stats = manager.get_stats()["servers"][name]
    # Do not serialize credentials, headers, the environment, remote descriptions or remote error messages.
    return {
        "name": name,
        "transport": config.transport,
        "enabled": config.enabled,
        "state": stats["state"],
        "tools": stats["tools"],
        "sign_in": credential_state(config),
        "url": _shown_url(config.url) if config.url else "",
        # the operator's two lists (None: every tool is offered) and what the server has
        "allowed_tools": config.allowed_tools,
        "auto_approve": config.auto_approve,
        "tool_names": manager.tool_names(name),
        "editable": config.transport != "stdio"
        or settings.get_bool("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS"),
    }


async def _edit(name: str, entry: dict | None, *, replace: bool = False) -> None:
    try:
        await write_server(
            name,
            entry,
            replace=replace,
            allow_stdio=settings.get_bool("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS"),
        )
    except ConfigError as e:
        raise HTTPException(e.status, str(e)) from None
    except OSError:
        raise HTTPException(
            500, "The MCP configuration could not be saved; check the host's storage."
        ) from None


def _can_sign_in(config: MCPServerConfig) -> None:
    if config.problem or not config.enabled or config.transport == "stdio":
        raise HTTPException(409, "Sign-in needs an enabled, valid remote server.")
    if any(k.lower() == "authorization" for k in config.headers):
        raise HTTPException(
            409, "Remove the fixed Authorization header before signing in."
        )


async def _resume(config: MCPServerConfig, attempt_id: str) -> SignIn:
    try:
        flow = await SignIn.resume(config.server_id, config.url)
    except SignInError:
        raise HTTPException(409, "No sign-in is waiting; begin a new one.") from None
    if flow.id != attempt_id:
        await flow.close()
        raise HTTPException(404, "No sign-in has this id for this server.")
    return flow


@router.get("")
async def list_servers(request: Request) -> dict:
    _admin(request)
    manager = await _manager(request)
    return {"servers": [_row(manager, name) for name in manager.get_stats()["servers"]]}


@router.post("")
async def add_server(request: Request) -> dict:
    _admin(request)
    body = await _body(request)
    name, entry = body.get("name"), body.get("config")
    if not isinstance(name, str) or not isinstance(entry, dict):
        raise HTTPException(400, "Give a server name and a config object.")
    await _edit(name, entry)
    manager = await _manager(request)
    return _row(manager, name)


@router.put("/{name}")
async def change_server(name: str, request: Request) -> dict:
    _admin(request)
    await _edit(name, await _body(request), replace=True)
    manager = await _manager(request)
    return _row(manager, name)


def _keeps_its_secrets(entry: dict, url: Any) -> None:
    """A saved header or client secret was given for one origin: an address at another does not get it."""
    saved = entry.get("headers") or (entry.get("auth") or {}).get("client_secret")
    if not saved or not isinstance(url, str):
        return
    try:
        moved = origin_of(url) != origin_of(entry.get("url", ""))
    except UrlNotAllowedError:
        return  # an address the editor itself refuses
    if moved:
        raise HTTPException(
            409,
            "The saved secret belongs to the old address. Give the headers again: use PUT, "
            "or remove the server and add it.",
        )


_PATCHABLE = {"url", "enabled", "allowed_tools", "auto_approve"}


@router.patch("/{name}")
async def patch_server(name: str, request: Request) -> dict:
    """Change some fields and keep the rest, so a console that is never given headers or auth settings cannot
    lose them. ``allowed_tools: null`` offers every tool again."""
    _admin(request)
    body = await _body(request)
    if not body or set(body) - _PATCHABLE:
        raise HTTPException(
            400, "Give any of url, enabled, allowed_tools and auto_approve."
        )
    try:
        entry = read_entry(name)
    except ConfigError as e:
        raise HTTPException(e.status, str(e)) from None
    _keeps_its_secrets(entry, body.get("url"))
    for key, value in body.items():
        if key == "allowed_tools" and value is None:
            entry.pop(key, None)
            continue
        entry[key] = value
    if "enabled" in body:
        entry.pop("disabled", None)
    await _edit(name, entry, replace=True)
    manager = await _manager(request)
    return _row(manager, name)


@router.delete("/{name}")
async def remove_server(name: str, request: Request) -> dict:
    _admin(request)
    manager = await _manager(request)
    _server(manager, name)
    await _edit(name, None)
    await manager.reload()
    return {"removed": True}


@router.post("/{name}/reconnect")
async def reconnect_server(name: str, request: Request) -> dict:
    _admin(request)
    manager = await _manager(request)
    _execution(_server(manager, name))
    await manager.reconnect(name)
    return _row(manager, name)


@router.post("/{name}/login")
async def begin_sign_in(name: str, request: Request) -> dict:
    _admin(request)
    manager = await _manager(request)
    config = _server(manager, name)
    _can_sign_in(config)
    scopes = (await _body(request)).get("scopes")
    if scopes is not None and not (
        isinstance(scopes, list) and all(isinstance(s, str) and s for s in scopes)
    ):
        raise HTTPException(400, "scopes must be a list of strings.")
    flow = SignIn(name, config.url, AuthSettings.read(config.auth), scopes=scopes)
    try:
        await flow.start()
        await flow.put_aside()
    except SignInError as e:
        raise HTTPException(400, str(e)) from None
    except OSError:
        raise HTTPException(
            500, "The sign-in could not be saved; check the host's storage."
        ) from None
    finally:
        await flow.close()
    return {"id": flow.id, "url": flow.url, "state": "waiting", "expires_in": 600}


@router.get("/{name}/login/{attempt_id}")
async def sign_in_status(name: str, attempt_id: str, request: Request) -> dict:
    _admin(request)
    config = _server(await _manager(request), name)
    try:
        flow = await SignIn.resume(name, config.url)
    except SignInError as e:
        made = TokenStore().load(name, config.url)
        state = (
            "completed"
            if made and made.sign_in_id == attempt_id
            else "expired"
            if e.code == "expired"
            else "not_waiting"
        )
        return {"id": attempt_id, "state": state}
    try:
        if flow.id != attempt_id:
            raise HTTPException(404, "No sign-in has this id for this server.")
        return {"id": attempt_id, "state": "waiting"}
    finally:
        await flow.close()


@router.post("/{name}/login/{attempt_id}/finish")
async def finish_sign_in(name: str, attempt_id: str, request: Request) -> dict:
    _admin(request)
    manager = await _manager(request)
    config = _server(manager, name)
    _can_sign_in(config)
    callback = (await _body(request)).get("callback_url")
    if not isinstance(callback, str):
        raise HTTPException(400, "Give the browser's final address in callback_url.")
    flow = await _resume(config, attempt_id)
    try:
        flow.submit(callback)
        await flow.wait()
    except SignInError as e:
        raise HTTPException(400, str(e)) from None
    except OSError:
        raise HTTPException(
            500,
            "The sign-in could not be saved; begin a new one after checking storage.",
        ) from None
    finally:
        await flow.close()
    await manager.reconnect(name)
    return {"id": attempt_id, "state": "completed", "server": _row(manager, name)}


@router.delete("/{name}/login/{attempt_id}")
async def cancel_sign_in(name: str, attempt_id: str, request: Request) -> dict:
    _admin(request)
    config = _server(await _manager(request), name)
    flow = await _resume(config, attempt_id)
    await flow.cancel()
    await flow.close()
    return {"id": attempt_id, "state": "cancelled"}


@router.post("/{name}/logout")
async def sign_out_server(name: str, request: Request) -> dict:
    _admin(request)
    manager = await _manager(request)
    config = _server(manager, name)
    _execution(config)
    try:
        revoked = await sign_out(name, config.url)
    except OSError:
        raise HTTPException(
            500, "The sign-in could not be removed; check the host's storage."
        ) from None
    await manager.reconnect(name)
    return {"signed_out": True, "revoked": bool(revoked)}
