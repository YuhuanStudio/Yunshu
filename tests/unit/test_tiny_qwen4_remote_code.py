"""The tiny Qwen4 checkpoint declares its own tokenizer and processor code, like the released one: with
``YUNSHU_TRUST_REMOTE_CODE`` off it must still serve text and images, without running any of it."""

import base64
import io
import json
import os
from pathlib import Path

import pytest

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths


def _model() -> Path:
    model = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY)) / "tiny/qwen4_moe"
    if not (model / "model.safetensors").is_file():
        pytest.skip("tiny/qwen4_moe is not installed")
    return model


@pytest.fixture(autouse=True)
def _fixed_machine(monkeypatch):
    """SPEC-116: the engine is started and served here, and the runner's gate reads the host. The test is about
    remote code, not the machine's free memory."""
    with fixed_host(monkeypatch):
        yield


async def test_text_and_image_load_without_the_checkpoints_code(monkeypatch):
    # source-scan: reads the checkpoint's own config (data) to prove it declares code; the engine itself is run
    model = _model()
    pytest.importorskip("mlx.core")
    from PIL import Image
    from transformers import dynamic_module_utils as dyn

    from yunshu_engine import remote_code
    from yunshu_engine.engine import Engine

    monkeypatch.delenv("YUNSHU_TRUST_REMOTE_CODE", raising=False)
    assert "auto_map" in json.loads((model / "tokenizer_config.json").read_text())
    remote_code.install()
    ran = []
    real = dyn.get_cached_module_file

    def watched(*a, **kw):
        ran.append(a)
        return real(*a, **kw)

    monkeypatch.setattr(dyn, "get_cached_module_file", watched)
    engine = Engine(str(model))
    await engine.start()
    try:
        assert engine._media_refusal is None and engine._processor is not None
        out = await engine.generate(
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=4,
            temperature=0.0,
        )
        assert out["completion_tokens"] > 0
        png = io.BytesIO()
        Image.new("RGB", (64, 64), (200, 30, 30)).save(png, "PNG")
        url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        seen = await engine.generate(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": "what is this?"},
                    ],
                }
            ],
            max_tokens=4,
            temperature=0.0,
        )
        assert seen["completion_tokens"] > 0
        assert seen["prompt_tokens"] > out["prompt_tokens"] + 3  # image tokens
    finally:
        await engine.stop()
    assert not ran  # none of the checkpoint's Python was imported
