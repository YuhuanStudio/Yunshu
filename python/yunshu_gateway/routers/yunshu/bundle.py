"""Diagnostics bundle manifest and download."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request

from ...auth_guard import check_permission as _check_permission
from ...console_contracts import BundleManifest, DiagnosticsBundle

router = APIRouter(tags=["yunshu"])

logger = logging.getLogger(__name__)


def bundle_manifest() -> dict:
    return {
        "object": "yunshu.bundle.manifest",
        "format": "application/json",
        "included": [
            "created",
            "version",
            "platform",
            "packages",
            "settings_changed",
            "paths",
            "doctor",
            "caches",
            "errors",
            "excluded",
        ],
        "redacted": [
            "credentials",
            "opaque_mcp_configuration",
            "log_payload_fragments",
        ],
        "excluded": ["prompts", "completions", "request_bodies", "model_weights"],
        "error_line_limit": 100,
        "error_line_max_chars": 300,
        "generator": "yunshu_gateway.diagnostics.bundle.build",
    }


@router.get("/yunshu/bundle/manifest", response_model=BundleManifest)
async def support_bundle_manifest(request: Request) -> dict:
    """Describe the same local diagnostics JSON produced by the CLI."""
    _check_permission(request, "can_manage_models")
    return bundle_manifest()


@router.get("/yunshu/bundle", response_model=DiagnosticsBundle)
async def support_bundle(request: Request):
    """Download the CLI diagnostics bundle; nothing is uploaded."""
    import asyncio

    from fastapi.responses import JSONResponse

    from yunshu_gateway.diagnostics.bundle import build

    _check_permission(request, "can_manage_models")
    host, port = request.scope.get("server") or ("127.0.0.1", 8000)
    data = await asyncio.to_thread(build, host=host, port=port)
    return JSONResponse(
        data,
        headers={
            "Content-Disposition": 'attachment; filename="yunshu-diagnostics.json"',
            "Cache-Control": "no-store",
        },
    )
