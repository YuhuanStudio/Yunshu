"""count_tokens charges an image by its size, as the model's processor would (B-292)."""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import pytest

from tests.support.wire_harness import install

Image = pytest.importorskip("PIL.Image")


def _image(side: int) -> dict:
    out = io.BytesIO()
    Image.new("RGB", (side, side)).save(out, "PNG")
    data = base64.b64encode(out.getvalue()).decode()
    source = {"type": "base64", "media_type": "image/png", "data": data}
    return {"type": "image", "source": source}


def test_a_large_image_counts_more_than_a_small_one(monkeypatch):
    client, engine = install(monkeypatch)
    engine._processor = SimpleNamespace(
        image_processor=SimpleNamespace(patch_size=14, merge_size=2)
    )

    def count(side):
        body = {
            "model": "scripted",
            "messages": [{"role": "user", "content": [_image(side)]}],
        }
        r = client.post("/v1/messages/count_tokens", json=body)
        assert r.status_code == 200, r.text
        return r.json()["input_tokens"]

    assert count(280) == count(56) + (280 // 28) ** 2 - (56 // 28) ** 2
