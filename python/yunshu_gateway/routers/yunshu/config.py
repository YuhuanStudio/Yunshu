"""Effective configuration view."""

from __future__ import annotations

import logging
from typing import Literal, cast

from fastapi import APIRouter, Request

from ...auth_guard import check_permission as _check_permission

router = APIRouter(tags=["yunshu"])

logger = logging.getLogger(__name__)


def _settings_auth_token() -> str | None:
    from yunshu_engine import settings as _s

    return cast("str | None", _s.get("YUNSHU_AUTH_TOKEN"))


@router.get("/yunshu/config")
async def effective_config(
    request: Request, include: Literal["stable", "all"] = "stable"
) -> dict:
    """Every setting with its effective value, default and source (cli / env / file /
    default), as ``yunshu config`` shows them. Secrets are masked (and URL user info).

    This is operator configuration (paths, endpoints, which tools are on), so when
    auth is configured it needs the ``admin`` scope: a managed key with only
    ``infer`` gets 403. With no auth configured it stays readable like inference."""
    from yunshu_gateway.security import key_store

    auth_on = bool(_settings_auth_token()) or key_store.get_store().has_keys()
    _check_permission(request, "admin" if auth_on else "can_infer")
    from yunshu_engine import settings as _settings

    levels = (
        ("stable",) if include == "stable" else ("stable", "experimental", "internal")
    )
    rows = _settings.effective(levels)
    from ..admin_settings import read_only_names

    locked = read_only_names(request)
    for r in rows:
        # PATCH refuses these for this caller (see admin_settings); the console shows them read-only.
        r["read_only"] = r["name"] in locked
        r["description"] = (r["description"] or "")[:240]
        if _settings.REGISTRY[r["name"]].secret:
            r["default"] = None if r["default"] is None else "***"
    try:
        warnings = _settings.validate(warn=False)
    except _settings.SettingError as exc:
        warnings = [str(exc)]
    experimental = [
        s for s in _settings.REGISTRY.values() if s.stability == "experimental"
    ]
    return {
        "object": "yunshu.config",
        "include": include,
        "settings": rows,
        "warnings": warnings,
        "experimental_count": len(experimental),
        "experimental_max": _settings.MAX_EXPERIMENTAL,
    }
