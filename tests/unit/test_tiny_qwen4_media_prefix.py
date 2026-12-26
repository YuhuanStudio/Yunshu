"""SPEC-90 on the real engine: a turn that adds a screenshot restores the turns before it (tiny Qwen4 checkpoint).

The unit tests of the content keys passed with a fake ``model_type`` while the engine keyed nothing: a Qwen4 checkpoint
declares ``qwen4_moe`` and its loaded model says ``qwen4_exp``. This loads the checkpoint and looks at what a turn
restores."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from pathlib import Path

import pytest

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")


def _image(turn: int) -> dict:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (448, 280), (40 * turn, 90, 160)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def test_a_turn_with_a_new_image_restores_the_turns_before_it(monkeypatch):
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "qwen4_moe_small"
    if not model.is_dir():
        model = root / "tiny" / "qwen4_moe_small"
    if not (model / "preprocessor_config.json").is_file():
        pytest.skip("tiny/qwen4_moe_small is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    # a full helper releases the entries this test is about (12-23, in company of seven workers)
    monkeypatch.setattr(
        "yunshu_engine.batch_runner.BatchRunner._shed_under_pressure", lambda self: None
    )
    monkeypatch.setattr(
        "yunshu_engine.apc_manager.YunshuAPCManager._memory_headroom",
        lambda self: 64 << 30,
    )

    from yunshu_engine.engine import Engine

    async def run() -> list[int]:
        engine = Engine(str(model))
        await engine.start()
        messages: list[dict] = [
            {"role": "system", "content": "You drive an app. " * 60}
        ]
        cached = []
        try:
            for turn in range(3):
                text = {"type": "text", "text": "Here is the screen. " * 40}
                messages.append({"role": "user", "content": [_image(turn), text]})
                out = await engine.generate(
                    messages=list(messages),
                    max_tokens=4,
                    temperature=0.0,
                    enable_thinking=False,
                )
                cached.append(out["cached_tokens"])
                messages.append({"role": "assistant", "content": "Done."})
        finally:
            await engine.stop()
        return cached

    with fixed_host(monkeypatch):
        cached = asyncio.run(run())
    assert cached[0] == 0
    assert cached[1] > 0 and cached[2] > cached[1], cached


# the loaded model's ``config.model_type`` is what mlx-vlm was handed, not what the checkpoint says; these read it for
# other things (speech models keep their names, the generic layer falls back to it only when no caller passed one)
LOADED_CONFIG_READERS = {
    "arch/generic/adapter.py",
    "tts_engine.py",
    "arch/yunmo_next/vlm.py",
    "arch/yunmo_next/model.py",
}


def test_no_declaration_is_asked_with_the_loaded_models_name():
    """A structure guard: a new reader of ``<loaded>.config.model_type`` must be looked at."""  # source-scan: structure guard
    import ast

    root = Path(__file__).parents[2] / "python" / "yunshu_engine"
    found = set()
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("_vendor/"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            owner = None
            if isinstance(node, ast.Attribute) and node.attr == "model_type":
                owner = node.value
            elif (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", "") == "getattr"
                and len(node.args) > 1
                and getattr(node.args[1], "value", None) == "model_type"
            ):
                owner = node.args[0]
            name = getattr(owner, "attr", getattr(owner, "id", ""))
            if name in ("config", "args", "cfg", "_args"):
                found.add(rel)
    assert found <= LOADED_CONFIG_READERS, found - LOADED_CONFIG_READERS


@pytest.mark.parametrize("name", ["qwen4_moe_small", "qwen35", "gemma4"])
def test_every_declared_trait_engages_on_the_loaded_checkpoint(name, monkeypatch):
    import json

    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / name
    if not model.is_dir():
        model = root / "tiny" / name
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{name} is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    from yunshu_engine.arch import registry
    from yunshu_engine.engine import Engine

    declared = registry.traits(
        json.loads((model / "config.json").read_text())["model_type"]
    )

    async def run() -> None:
        engine = Engine(str(model))
        await engine.start()
        try:
            if engine._has_vision:
                assert engine._batch_runner.probe_render is not None
            if declared.chat_encoder:
                encoder = registry.chat_encoder(engine._config["model_type"])
                assert engine._tokenizer.chat_template == encoder.TEMPLATE_MARKERS
            if declared.prefill_step and engine._family_hooks().own_forward:
                assert engine._batch_runner.driver.chunk == declared.prefill_step
        finally:
            await engine.stop()

    with fixed_host(monkeypatch):
        asyncio.run(run())
