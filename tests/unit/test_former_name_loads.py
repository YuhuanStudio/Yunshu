"""A name stored before a model's folder was replaced (a pin, a reload after a maintenance pause, YUNSHU_MODEL) loads
the replacement: the reload used the old name once and failed."""

import asyncio
import json
import struct

from yunshu_engine.model_discovery import resolve_model_ref
from yunshu_engine.model_manager import ModelManager, ModelType

OLD, NEW = "Z-Image-Turbo-MLX-4bit", "Z-Image-Turbo-mflux-4bit"


def _former(root):
    (root / "transformer").mkdir(parents=True)
    (root / "quantize_config.json").write_text("{}")
    (root / "config.json").write_text("{}")
    header = json.dumps({"__metadata__": {}}).encode()
    (root / "transformer" / "a.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header
    )


def _new(root):
    for part in ("text_encoder", "transformer", "vae"):
        (root / part).mkdir(parents=True)
        (root / part / "0.safetensors").write_bytes(b"\0" * 16)
    (root / "tokenizer").mkdir()
    (root / "tokenizer" / "tokenizer.json").write_text("{}")


def test_a_default_model_setting_with_the_old_name(tmp_path):
    _new(tmp_path / NEW)
    for ref in (OLD, str(tmp_path / OLD)):
        assert resolve_model_ref(ref, tmp_path) == str(tmp_path / NEW)
    _former(tmp_path / OLD)
    assert resolve_model_ref(OLD, tmp_path) == str(tmp_path / NEW)


def test_the_old_name_stays_without_the_replacement(tmp_path):
    _former(tmp_path / OLD)
    assert resolve_model_ref(OLD, tmp_path) == str(tmp_path / OLD)


def test_reload_and_pin_by_the_old_name(tmp_path, monkeypatch):
    manager = ModelManager()
    _new(tmp_path / NEW)
    manager.register_model(NEW, str(tmp_path / NEW), model_type=ModelType.IMAGE_GEN)
    assert manager.set_pinned(OLD)
    assert manager.get_entry(NEW).is_pinned
    asked = []

    async def once(model_id, *a):
        asked.append(model_id)
        return "engine"

    monkeypatch.setattr(manager, "_get_engine_once", once)
    assert asyncio.run(manager.get_engine(OLD)) == "engine"
    assert asked == [NEW]
