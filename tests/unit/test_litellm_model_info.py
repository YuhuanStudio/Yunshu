"""``/model/info`` in LiteLLM's shape: a client that reads ``mode`` or ``supported_endpoints`` tells pictures
from chat."""

from __future__ import annotations

import json
import struct

from fastapi import FastAPI
from fastapi.testclient import TestClient

from yunshu_engine.model_manager import ModelManager
from yunshu_gateway.routers import models


def _model(root, name, config=None, index=None):
    path = root / name
    path.mkdir()
    if config:
        (path / "config.json").write_text(json.dumps(config))
    if index:
        (path / "model_index.json").write_text(json.dumps(index))
    head = json.dumps(
        {name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode()
    (path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(head)) + head + b"\0\0\0\0"
    )


def test_modes_and_endpoints(tmp_path):
    from yunshu_gateway.registry import _discover_models

    _model(
        tmp_path,
        "chat",
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
    )
    _model(tmp_path, "pictures", index={"_class_name": "ZImagePipeline"})
    _model(tmp_path, "speech", {"model_type": "kokoro"})
    _model(tmp_path, "heard", {"model_type": "whisper"})

    class Registry:
        model_manager = ModelManager()

    _discover_models(Registry.model_manager, str(tmp_path))
    app = FastAPI()
    app.state.registry = Registry()
    app.include_router(models.litellm_router)
    client = TestClient(app, client=("127.0.0.1", 1), base_url="http://127.0.0.1")
    for path in ("/model/info", "/v1/model/info"):
        rows = {r["model_name"]: r for r in client.get(path).json()["data"]}
        assert {k: r["model_info"]["mode"] for k, r in rows.items()} == {
            "chat": "chat",
            "pictures": "image_generation",
            "speech": "audio_speech",
            "heard": "audio_transcription",
        }
        endpoints = rows["pictures"]["model_info"]["supported_endpoints"]
        assert any(e.endswith("/images/generations") for e in endpoints)
        assert any(e.endswith("/images/edits") for e in endpoints)
        assert rows["chat"]["litellm_params"] == {"model": "chat"}
        assert None not in rows["chat"]["model_info"].values()
