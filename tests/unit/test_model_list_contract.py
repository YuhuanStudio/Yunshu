"""The contract of ``GET /v1/models``: every top-level key is somebody's, with that somebody's values, and nothing
is sent empty. The table in docs/guides/API_SURFACE.md says the same; ``OWNERS`` here is checked against it."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from anthropic.types import ModelInfo
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types import Model

from yunshu_engine.model_card import ModelCard, _modalities
from yunshu_engine.model_manager import ModelManager
from yunshu_gateway.model_card_formats import (
    OPENROUTER_PARAMETERS,
    openai_model,
)
from yunshu_gateway.routers import models as models_router

ROOT = Path(__file__).resolve().parents[2]

OWNERS = {
    "id": "OpenAI",
    "object": "OpenAI",
    "created": "OpenAI",
    "owned_by": "OpenAI",
    "type": "Anthropic",
    "display_name": "Anthropic",
    "created_at": "Anthropic",
    "lifecycle": "Anthropic",
    "max_input_tokens": "Anthropic",
    "max_tokens": "Anthropic",
    "capabilities": "Anthropic, Mistral",
    "name": "OpenRouter",
    "canonical_slug": "OpenRouter",
    "description": "OpenRouter",
    "context_length": "OpenRouter",
    "architecture": "OpenRouter",
    "pricing": "OpenRouter",
    "top_provider": "OpenRouter",
    "supported_parameters": "OpenRouter",
    "default_parameters": "OpenRouter",
    "supported_voices": "OpenRouter",
    "root": "vLLM",
    "parent": "vLLM",
    "max_model_len": "vLLM",
    "permission": "vLLM",
    "publisher": "LM Studio",
    "model_type": "OpenRouter",
    "yunshu": "Yunshu",
}
# null by the owner's own definition
NULLABLE = {"parent", "default_parameters"}

ANTHROPIC_CAPABILITIES = {
    "async_tools",
    "server_tools",
    "batch",
    "citations",
    "code_execution",
    "context_management",
    "effort",
    "image_input",
    "pdf_input",
    "structured_outputs",
    "thinking",
}
# mistralai 3.14.0 ModelCapabilities
MISTRAL_CAPABILITIES = {
    "completion_chat",
    "function_calling",
    "reasoning",
    "completion_fim",
    "fine_tuning",
    "vision",
    "ocr",
    "classification",
    "moderation",
    "embedding",
    "audio",
    "audio_transcription",
    "audio_transcription_realtime",
    "audio_speech",
}
OR_INPUT = {"text", "image", "audio", "file", "video"}
OR_OUTPUT = {
    "text",
    "image",
    "video",
    "audio",
    "speech",
    "transcription",
    "embeddings",
    "rerank",
    "decisions",
}


def check(entry: dict) -> None:
    assert set(entry) <= set(OWNERS), set(entry) - set(OWNERS)
    for key, value in entry.items():
        assert key in NULLABLE or value not in (None, "", {}), key
    Model.model_validate(entry)
    info = ModelInfo.model_validate(entry)
    assert info.lifecycle == "active"
    assert info.capabilities is not None
    caps = entry["capabilities"]
    assert set(caps) == ANTHROPIC_CAPABILITIES | MISTRAL_CAPABILITIES
    assert all(isinstance(caps[k], bool) for k in MISTRAL_CAPABILITIES)
    assert all(isinstance(caps[k], dict) for k in ANTHROPIC_CAPABILITIES)
    arch = entry["architecture"]
    assert set(arch["input_modalities"]) <= OR_INPUT
    assert set(arch.get("output_modalities", [])) <= OR_OUTPUT
    assert set(entry["supported_parameters"]) <= OPENROUTER_PARAMETERS
    # model_type follows from the output modalities: chat, else OpenRouter's first output word
    outputs = arch.get("output_modalities", [])
    if entry.get("model_type") == "chat":
        assert outputs[0] == "text"
    else:
        assert entry.get("model_type") == (outputs[0] if outputs else None)
        assert entry.get("model_type") in OR_OUTPUT | {None}
    # no contradiction between two fields
    assert caps["image_input"]["supported"] == ("image" in arch["input_modalities"])
    assert caps["function_calling"] <= ("tools" in entry["supported_parameters"])
    for key in ("context_length", "max_model_len", "max_input_tokens"):
        assert entry.get(key) == entry.get("context_length")
    assert (None not in entry["top_provider"].values()) and entry["top_provider"].get(
        "context_length"
    ) == entry.get("context_length")


def _model(
    root: Path, name: str, config: dict | None = None, index: dict | None = None
):
    path = root / name
    path.mkdir()
    if config is not None:
        (path / "config.json").write_text(json.dumps(config))
    if index is not None:
        (path / "model_index.json").write_text(json.dumps(index))
    head = json.dumps(
        {name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode()
    (path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(head)) + head + b"\0\0\0\0"
    )


LLAMA = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
KINDS = {
    "chat": (LLAMA, None),
    "vlm": (
        {
            "model_type": "qwen2_5_vl",
            "vision_config": {},
            "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        },
        None,
    ),
    "stt": ({"model_type": "whisper"}, None),
    "tts": ({"model_type": "kokoro"}, None),
    "pictures": (None, {"_class_name": "ZImagePipeline"}),
    "embed": ({"model_type": "bert", "architectures": ["BertModel"]}, None),
    "rerank": (
        {
            "model_type": "bert",
            "architectures": ["BertForSequenceClassification"],
            "num_labels": 1,
        },
        None,
    ),
    "ocr": (
        {"model_type": "glm_ocr", "vision_config": {}, "architectures": ["X"]},
        None,
    ),
}


def test_the_real_list_of_every_kind_keeps_the_contract(tmp_path):
    from yunshu_gateway.registry import _discover_models

    for name, (config, index) in KINDS.items():
        _model(tmp_path, name, config, index)

    class Registry:
        model_manager = ModelManager()

    _discover_models(Registry.model_manager, str(tmp_path))
    app = FastAPI()
    app.state.registry = Registry()
    app.include_router(models_router.router, prefix="/v1")
    client = TestClient(app, client=("127.0.0.1", 1), base_url="http://127.0.0.1")
    listed = client.get("/v1/models").json()
    assert set(listed) <= {
        "object",
        "data",
        "has_more",
        "first_id",
        "last_id",
        "yunshu",
    }
    assert {m["id"] for m in listed["data"]} == set(KINDS)
    for entry in listed["data"]:
        check(entry)
    words = {m["id"]: m.get("model_type") for m in listed["data"]}
    assert words == {
        "chat": "chat",
        "vlm": "chat",
        "stt": "transcription",
        "tts": "speech",
        "pictures": "image",
        "embed": "embeddings",
        "rerank": "rerank",
        "ocr": "text",
    }


@pytest.mark.parametrize(
    "kind",
    [
        "chat",
        "vlm",
        "omni",
        "embedding",
        "reranker",
        "asr",
        "tts",
        "sts",
        "image",
        "ocr",
        "video",
        "classifier",
        "decision",
        "drafter",
        "encoder",
    ],
)
def test_every_kind_keeps_the_contract(kind):
    card = ModelCard(id="m", display_name="M", kind=kind, created=1)
    card.input_modalities, card.output_modalities = _modalities(kind, ROOT, {})
    check(openai_model(card))


def test_the_docs_table_names_the_same_owners():
    text = (ROOT / "docs/guides/API_SURFACE.md").read_text()
    table = text.split("### The `/v1/models` contract", 1)[1].split("\n### ", 1)[0]
    rows = dict(
        line.strip("|").split("|")[:2]
        for line in table.splitlines()
        if line.startswith("| `")
    )
    said = {
        key.strip().strip("`"): owner.strip()
        for keys, owner in rows.items()
        for key in keys.split(",")
    }
    assert said == OWNERS
