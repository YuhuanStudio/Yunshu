"""A bound VLM checkpoint cannot be replaced through the model-manager load API."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException, Request

from tests.support.gateway_registry import fake_request, registry
from yunshu_engine.engine import Engine
from yunshu_gateway.routers import models


def test_single_engine_load_rejects_without_calling_bound_loader(monkeypatch):
    # Do not initialize or load MLX: the old failure is Python argument binding.
    engine = Engine.__new__(Engine)
    engine._model_path = "bound-model"
    monkeypatch.setattr(registry(), "engine", engine)
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setattr(models, "_check_permission", lambda *args: None)
    monkeypatch.setattr(models, "log_operation", lambda *args, **kwargs: None)
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/models/load",
            "headers": [],
            "app": fake_request().app,
        }
    )
    with ThreadPoolExecutor(1) as pool:
        monkeypatch.setattr("yunshu_engine.mlx_executor.get_mlx_executor", lambda: pool)
        with pytest.raises(HTTPException) as exc:
            asyncio.run(
                models.load_model(models.LoadModelRequest(model="bound-model"), request)
            )
    assert exc.value.status_code == 400
    assert "model manager" in exc.value.detail
    assert engine._model_path == "bound-model"
    assert "bound-model" not in models._model_ops_inflight
