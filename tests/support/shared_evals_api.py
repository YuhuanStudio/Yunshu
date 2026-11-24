"""Shared helpers of test_evals_api.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import openai
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway import evals_runner, files_store
from yunshu_gateway.routers import evals, files


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_EVALS_DIR", str(tmp_path / "evals"))
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.setenv("YUNSHU_CHAT_COMPLETIONS_DIR", str(tmp_path / "chats"))
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    files_store.reset_store()
    calls = []
    state = {"slow": False, "error": False, "canceled": False}

    @asynccontextmanager
    async def lifespan(app):
        yield
        await evals_runner.stop()

    app = FastAPI(lifespan=lifespan)
    app.state.registry = registry()
    app.include_router(evals.router, prefix="/v1")
    app.include_router(files.router, prefix="/v1")

    @app.post("/v1/chat/completions")
    async def engine(request: Request):
        body = await request.json()
        calls.append(body)
        if state["slow"]:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                state["canceled"] = True
                raise
        if state["error"]:
            return {"error": "bad model"}
        schema = (
            (body.get("response_format") or {}).get("json_schema", {}).get("schema", {})
        )
        content = (
            '{"label":"good"}'
            if "label" in schema.get("properties", {})
            else '{"score":0.75}'
            if schema
            else "hello"
        )
        return dict(
            choices=[
                dict(
                    message=dict(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=dict(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        )

    with TestClient(app) as client:
        sdk = openai.OpenAI(
            base_url="http://testserver/v1", api_key="x", http_client=client
        )
        yield sdk, client, calls, state
    files_store.reset_store()
