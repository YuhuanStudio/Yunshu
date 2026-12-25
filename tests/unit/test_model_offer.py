"""One rule for what the model lists offer: only what answers, once; hidden names keep working where they are used."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yunshu_engine import model_offer
from yunshu_engine.model_manager import ModelManager, ModelType, _detect_model_type
from yunshu_gateway.routers import models as models_router


def _weights(path: Path, seed: int = 1, name: str = "w", file="model.safetensors"):
    data = bytes([seed]) * 8
    head = json.dumps(
        {name: {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    ).encode()
    (path / file).write_bytes(struct.pack("<Q", len(head)) + head + data)


def _model(root: Path, name: str, config: dict | None = None, seed: int = 1) -> Path:
    path = root / name
    path.mkdir(parents=True)
    if config is not None:
        (path / "config.json").write_text(json.dumps(config))
    _weights(path, seed)
    return path


LLAMA = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}


def _tree(root: Path) -> None:
    """A models directory with one of everything, some of it named to mislead."""
    _model(root, "chat-7b", LLAMA, seed=1)
    # ordinary text models named like parts, and lying next to parts: never hidden
    _model(root, "vae", LLAMA, seed=2)
    _model(root, "unet", LLAMA, seed=3)
    _model(root, "text_encoder", LLAMA, seed=4)
    _model(root, "controlnet-llm", LLAMA, seed=5)
    sdxl = root / "sdxl"
    _model(sdxl, "unet2", {"_class_name": "UNet2DConditionModel"})
    _model(
        sdxl,
        "te",
        {"model_type": "clip_text_model", "architectures": ["CLIPTextModel"]},
    )
    _model(sdxl, "vae2", {"_class_name": "AutoencoderKL"})
    _model(root, "loose-lora", None, seed=6)
    _model(
        root,
        "drafter",
        {"model_type": "qwen3", "architectures": ["DFlashDraftModel"]},
        seed=7,
    )
    _model(
        root, "bert-mlm", {"model_type": "bert", "architectures": ["BertForMaskedLM"]}
    )
    _model(root, "mystery", {"model_type": "nobody_knows_this"}, seed=9)
    half = _model(root, "half", LLAMA, seed=10)
    (half / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model.safetensors", "b": "gone.safetensors"}})
    )
    copy = _model(root, "chat-7b-sharded-copy", LLAMA, seed=1)
    assert copy.is_dir()


def _manager(root: Path) -> ModelManager:
    from yunshu_gateway.registry import _discover_models

    manager = ModelManager()
    _discover_models(manager, str(root))
    return manager


HIDDEN = {
    "unet2": "part",
    "te": "part",
    "vae2": "part",
    "loose-lora": "weights_only",
    "drafter": "drafter",
    "bert-mlm": "encoder",
    "half": "incomplete",
    "chat-7b-sharded-copy": "alias",
}
SHOWN = {"chat-7b", "vae", "unet", "text_encoder", "controlnet-llm", "mystery"}


def test_only_what_is_known_not_to_be_a_model_is_left_out(tmp_path):
    _tree(tmp_path)
    manager = _manager(tmp_path)
    out = model_offer.left_out(manager.list_entries())
    assert {k: v[0] for k, v in out.items()} == HIDDEN
    assert {e.model_id for e in manager.list_entries()} - set(out) == SHOWN
    # every name stays registered: a drafter, a LoRA or a copy is still found by it
    assert {e.model_id for e in manager.list_entries()} == SHOWN | set(HIDDEN)


def test_a_loaded_one_always_shows_and_a_change_on_disk_is_seen(tmp_path):
    _tree(tmp_path)
    manager = _manager(tmp_path)
    manager.get_entry("drafter").is_loaded = True
    assert "drafter" not in model_offer.left_out(manager.list_entries())
    (tmp_path / "half" / "gone.safetensors").write_bytes(b"x")
    assert "half" not in model_offer.left_out(manager.list_entries())


def test_the_list_keeps_its_shape_and_a_chat_picker_gets_only_chat(tmp_path):
    _tree(tmp_path)
    _model(tmp_path, "e5", {"model_type": "bert", "architectures": ["BertModel"]}, 11)
    app = FastAPI()

    class Registry:
        model_manager = _manager(tmp_path)

    app.state.registry = Registry()
    app.include_router(models_router.router, prefix="/v1")
    c = TestClient(app, client=("127.0.0.1", 1), base_url="http://127.0.0.1")
    plain = c.get("/v1/models").json()
    assert plain["object"] == "list"
    assert {m["id"] for m in plain["data"]} == SHOWN | {"e5"}
    chat = c.get("/v1/models", headers={"anthropic-version": "2023-06-01"}).json()
    assert {m["id"] for m in chat["data"]} == SHOWN
    assert set(chat) == set(plain)
    assert set(chat["data"][0]) == set(plain["data"][0])
    # asked by name it is answered as before
    assert c.get("/v1/models/drafter").status_code == 200


@pytest.mark.parametrize(
    "name,config,kind",
    [
        (
            "csm",
            {
                "model_type": "sam",
                "audio_num_codebooks": 32,
                "audio_vocab_size": 2051,
                "backbone_flavor": "llama-1B",
            },
            ModelType.TTS,
        ),
        (
            "parakeet",
            {"target": "nemo.collections.asr.models.rnnt_bpe_models.X"},
            ModelType.ASR,
        ),
        ("orpheus-3b", {**LLAMA, "vocab_size": 156940}, ModelType.TTS),
        ("orpheus-chat", {**LLAMA, "vocab_size": 128256}, ModelType.LLM),
    ],
)
def test_speech_checkpoints_that_were_listed_as_chat(tmp_path, name, config, kind):
    assert _detect_model_type(str(_model(tmp_path, name, config))) == kind
