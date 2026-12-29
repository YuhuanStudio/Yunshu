"""One rule for what the model lists offer: only what answers, once; hidden names keep working where they are used."""

from __future__ import annotations

import asyncio
import json
import shutil
import struct
import threading
import time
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


async def test_a_disk_that_hangs_delays_neither_the_status_nor_another_request(
    tmp_path, monkeypatch
):
    _tree(tmp_path)
    manager = _manager(tmp_path)
    first = await model_offer.lists(manager)
    gate = threading.Event()
    real = model_offer._compute

    def hung(entries):
        gate.wait(20)
        return real(entries)

    monkeypatch.setattr(model_offer, "_compute", hung)
    monkeypatch.setattr(model_offer._Kept, "keep_s", 0.0)
    ticks = []

    async def other_request():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    beat = asyncio.create_task(other_request())
    try:
        start = time.monotonic()
        for _ in range(5):
            assert await model_offer.lists(manager) == first
        await asyncio.sleep(0.1)
        assert time.monotonic() - start < 1.0 and len(ticks) > 5
        # one computation, however many asked while the disk hung
        task = manager._offer_lists.task
        await model_offer.lists(manager)
        assert manager._offer_lists.task is task
        monkeypatch.setattr(model_offer._Kept, "fresh_wait_s", 0.05)
        assert await model_offer.lists(manager, fresh=True) == first
    finally:
        gate.set()
        beat.cancel()
        await manager._offer_lists.task


async def test_the_first_answer_waits_off_the_loop(tmp_path, monkeypatch):
    _tree(tmp_path)
    manager = _manager(tmp_path)
    real = model_offer._compute
    threads = []

    def seen(entries):
        threads.append(threading.current_thread())
        return real(entries)

    monkeypatch.setattr(model_offer, "_compute", seen)
    out = await model_offer.lists(manager)
    assert set(out.left_out) == set(HIDDEN) and out.unknown == {"mystery"}
    assert threads and threads[0] is not threading.main_thread()


async def test_loaded_shows_at_once_and_a_deleted_one_goes_within_the_period(
    tmp_path, monkeypatch
):
    _tree(tmp_path)
    manager = _manager(tmp_path)
    assert "drafter" in (await model_offer.lists(manager)).left_out
    manager.get_entry("drafter").is_loading = True
    assert "drafter" not in (await model_offer.lists(manager)).left_out
    await manager._offer_lists.task
    shutil.rmtree(tmp_path / "mystery")
    assert "mystery" not in (await model_offer.lists(manager)).left_out  # kept
    monkeypatch.setattr(model_offer._Kept, "keep_s", 0.0)
    await model_offer.lists(manager)
    await manager._offer_lists.task
    monkeypatch.setattr(model_offer._Kept, "keep_s", 30.0)
    assert (await model_offer.lists(manager)).left_out["mystery"][0] == "missing"


def test_a_rule_that_fails_leaves_nothing_out_and_breaks_no_list(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from yunshu_engine import model_offer

    def broken(_entries):
        raise RuntimeError("a directory nobody foresaw")

    monkeypatch.setattr(model_offer, "_compute", broken)
    entry = SimpleNamespace(
        model_id="m", model_path="/m", is_loaded=False, is_loading=False
    )
    manager = SimpleNamespace(list_entries=lambda: [entry])
    for fresh in (False, True):
        got = asyncio.run(model_offer.lists(manager, fresh=fresh))
        assert got.left_out == {}


def test_undeclared_picture_variants_are_left_out_without_tracebacks(tmp_path, caplog):
    _model(tmp_path, "chat", LLAMA)
    for name, cls in [
        ("flux-dev", "FluxPipeline"),
        ("FLUX.2-klein-9B", "Flux2KleinPipeline"),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "model_index.json").write_text(json.dumps({"_class_name": cls}))
        for part in ("transformer", "vae", "text_encoder"):
            (folder / part).mkdir()
            _weights(folder / part)
        assert model_offer.reason_left_out(folder, "IMAGE_GEN") == "undeclared_picture"
    app = FastAPI()
    manager = _manager(tmp_path)
    app.state.registry = type("Registry", (), {"model_manager": manager})()
    app.include_router(models_router.router, prefix="/v1")
    with TestClient(app) as client:
        for _ in range(2):
            response = client.get("/v1/models")
            assert response.status_code == 200
            assert {m["id"] for m in response.json()["data"]} == {"chat"}
    assert set(manager._offer_lists.value.left_out) == {"flux-dev", "FLUX.2-klein-9B"}
    assert all(record.exc_info is None for record in caplog.records)
    assert "could not read the parameters" not in caplog.text
    assert "undeclared_picture" in model_offer.REASONS
