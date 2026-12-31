"""What the media prefix probe finds on every tiny VLM checkpoint: a change that switches one off is noticed here."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from pathlib import Path

import pytest

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")
# real checkpoints from disk: minutes and tens of gigabytes a case on the CPU
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

# checkpoint -> what the probe found ("" = each image keyed at its own position, else the failing property)
FOUND: dict[str, str] = {
    "qwen4_moe_small": "",
    "qwen35": "",
    "gemma4": "",
    "lfm2_vl": "",
    "inkling2": "",
}


def _image() -> dict:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (200, 40, 40)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


@pytest.mark.parametrize("name", sorted(FOUND))
def test_probe_result(name, monkeypatch):
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / name
    if not model.is_dir():
        model = root / "tiny" / name
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{name} is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    from yunshu_engine.engine import Engine

    async def run() -> str:
        engine = Engine(str(model))
        await engine.start()
        try:
            if not engine._has_vision or engine._processor is None:
                pytest.skip(f"tiny/{name} has no image processor")
            await engine.generate(
                messages=[
                    {
                        "role": "user",
                        "content": [_image(), {"type": "text", "text": "hi"}],
                    }
                ],
                max_tokens=1,
            )
            return engine._batch_runner.__dict__.get("_media_probe", "never probed")
        finally:
            await engine.stop()

    # SPEC-112/116: the gate reads the host; this test is about the probe, not the machine's free memory
    with fixed_host(monkeypatch):
        assert asyncio.run(run()) == FOUND[name]
