"""Shared helpers of test_api_keys.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from fastapi import FastAPI

from tests.support.gateway_registry import registry
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import admin_keys
from yunshu_gateway.auth_guard import check_permission as _check_permission


def make_app():
    app = FastAPI()
    app.state.registry = registry()
    app.state.registry = registry()
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_keys.router, prefix="/v1")

    @app.post("/v1/chat/completions")
    async def chat(request: __import__("fastapi").Request):
        _check_permission(request, "can_infer")
        return {"ok": True}

    @app.post("/v1/messages")
    async def msgs(request: __import__("fastapi").Request):
        _check_permission(request, "can_infer")
        return {"ok": True}

    @app.post("/v1/models/load")
    async def load(request: __import__("fastapi").Request):
        _check_permission(request, "can_load_models")
        return {"ok": True}

    return app


def H(secret):
    return {"Authorization": f"Bearer {secret}"}
