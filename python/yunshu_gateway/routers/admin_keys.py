"""Admin API for the local API-key store (``admin`` scope; the YUNSHU_AUTH_TOKEN is an admin key)."""

from __future__ import annotations

import asyncio
import os
import pwd
import re
import shlex
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from yunshu_engine import paths

from ..auth_guard import check_permission as _check_permission
from ..local_operator import this_machine
from ..security import key_store, session_secrets

router = APIRouter(tags=["yunshu-keys"])

_FIELDS = ("requests", "prompt_tokens", "completion_tokens", "cached_tokens", "errors")


class SessionSecret(BaseModel):
    secret: str = Field(min_length=1, max_length=200)


class KeyCreate(BaseModel):
    name: str
    scopes: list[str] | None = None
    quotas: dict[str, int | None] | None = None
    expires: float | None = None  # epoch seconds
    request_class: str = Field(default="interactive", alias="class")


def _account_home() -> Path:
    """The account's home, whatever ``HOME`` this process was started with."""
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (KeyError, OSError):
        return Path.home()


def _shell(path: str) -> str:
    home = str(_account_home())
    rest = path[len(home) :]
    if path.startswith(home + os.sep) and shlex.quote(rest) == rest:
        return "~" + rest
    return shlex.quote(path)


def _runs(script: Path) -> bool:
    """The script exists and the interpreter it names does too (a renamed venv leaves a stale shebang)."""
    try:
        head = script.read_bytes()[:1024].decode("utf-8", "replace")
    except OSError:
        return False
    named = re.findall(r"(/[^'\"\n ]*python[0-9.]*)", "\n".join(head.splitlines()[:3]))
    return all(Path(p).exists() for p in named)


def create_key_command() -> str:
    """``yunshu keys create`` as it works in a Terminal on this Mac: this server's own install and state
    directory, not whatever ``yunshu`` is first on the PATH."""
    script = Path(sys.executable).with_name("yunshu")
    cli = (
        _shell(str(script))
        if _runs(script)
        else f"{_shell(sys.executable)} -m yunshu_cli"
    )
    env = []
    source = [
        p
        for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if p and (Path(p) / "yunshu_cli").is_dir()
    ]
    if source:
        env.append(f"PYTHONPATH={_shell(str(Path(source[0]).resolve()))}")
    state = paths.home()
    if state.resolve() != (_account_home() / ".yunshu").resolve():
        env.append(f"YUNSHU_HOME={_shell(str(state))}")
    return " ".join([*env, cli, "keys create console --scope admin --copy"])


def _admin(request: Request) -> key_store.KeyStore:
    _check_permission(request, "admin")
    return key_store.get_store()


def _get(store: key_store.KeyStore, key_id: str) -> key_store.KeyRecord:
    rec = store._keys.get(key_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found")
    return rec


async def _write(fn: Callable[..., Any], *args: Any) -> Any:
    """A key change runs off the event loop: it may wait for the key file's lock."""
    try:
        return await asyncio.to_thread(fn, *args)
    except key_store.KeyFileBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:  # removed by another process meanwhile
        raise HTTPException(status_code=404, detail="API key not found") from exc


@router.post("/yunshu/session-secrets")
async def register_session_secret(body: SessionSecret, request: Request) -> dict:
    """Register, or extend, an inference-only credential held in memory (``security/session_secrets.py``)."""
    _check_permission(request, "admin")
    try:
        expires = session_secrets.register(body.secret)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"object": "yunshu.session_secret", "expires": expires}


@router.post("/yunshu/session-secrets/revoke")
async def revoke_session_secret(body: SessionSecret, request: Request) -> dict:
    _check_permission(request, "admin")
    session_secrets.forget(body.secret)
    return {"object": "yunshu.session_secret", "deleted": True}


@router.get("/yunshu/key-help")
async def key_help(request: Request) -> dict:
    """The command that makes an admin key for THIS server. Public: the console asks for it exactly when the
    caller has no working key. Paths under the user's home are written with ``~``."""
    return {
        "object": "yunshu.key_help",
        "command": await asyncio.to_thread(create_key_command),
        "same_machine": this_machine(request),
    }


@router.get("/yunshu/keys")
async def list_keys(request: Request) -> dict:
    store = _admin(request)
    data = store.list_keys()
    problem = (
        {"reason": store.problem, "path": str(store.path)} if store.problem else None
    )
    return {"object": "list", "data": data, "problem": problem}


@router.post("/yunshu/keys", status_code=201)
async def create_key(body: KeyCreate, request: Request) -> dict:
    store = _admin(request)
    try:
        rec, secret = await _write(
            store.create,
            body.name,
            body.scopes,
            body.quotas,
            body.expires,
            body.request_class,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # The secret is shown exactly once; only its hash is stored.
    return {**store.public(rec), "secret": secret}


@router.patch("/yunshu/keys/{key_id}")
async def patch_key(key_id: str, request: Request, body: dict[str, Any]) -> dict:
    store = _admin(request)
    _get(store, key_id)
    unknown = set(body) - {"name", "enabled", "scopes", "quotas", "expires", "class"}
    if unknown:
        raise HTTPException(
            status_code=400, detail=f"unknown field {sorted(unknown)[0]!r}"
        )
    try:
        rec = await _write(store.update, key_id, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return store.public(rec)


@router.delete("/yunshu/keys/{key_id}")
async def delete_key(key_id: str, request: Request) -> dict:
    store = _admin(request)
    _get(store, key_id)
    await _write(store.delete, key_id)
    return {"id": key_id, "object": "api_key", "deleted": True}


@router.post("/yunshu/keys/{key_id}/rotate")
async def rotate_key(key_id: str, request: Request) -> dict:
    store = _admin(request)
    _get(store, key_id)
    rec, secret = await _write(store.rotate, key_id)
    return {**store.public(rec), "secret": secret}


@router.get("/yunshu/usage")
async def usage(
    request: Request,
    key: str | None = None,
    since: str | None = Query(None, description="YYYY-MM-DD or a day count like 7d"),
    group: str = Query("day", pattern="^(day|key|total)$"),
) -> dict:
    store = _admin(request)
    since_day = _since(since)
    rows = store.usage(key, since_day)
    if group == "day":
        data: list[dict] = rows
    else:
        agg: dict[str, dict] = {}
        for r in rows:
            k = r["key"] if group == "key" else "total"
            a = agg.setdefault(
                k, {"key": k if group == "key" else None, **{f: 0 for f in _FIELDS}}
            )
            if group == "key":
                a["name"] = r["name"]
            for f in _FIELDS:
                a[f] += r[f]
        data = list(agg.values())
    return {"object": "list", "group": group, "since": since_day, "data": data}


def _since(since: str | None) -> str | None:
    if not since:
        return None
    try:
        if since.endswith("d") and since[:-1].isdigit():
            day = datetime.now(UTC) - timedelta(days=int(since[:-1]))
            return day.strftime("%Y-%m-%d")
        return datetime.strptime(since, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="since must be YYYY-MM-DD or like '7d'"
        ) from exc
