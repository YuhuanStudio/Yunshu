"""/v1/messages/count_tokens, through the real route with a scripted engine.

A text tokenizer renders an image block to ~0 tokens, but the real /messages path bills a VLM
estimate per image, so count_tokens must add IMAGE_TOKEN_ESTIMATE per image or a client budgeting
on it undercounts. The scripted engine's tokenizer has no chat template, so these requests also
cover the plain-join fallback: list-valued (image / multimodal) content must be flattened to text
there instead of failing with a 500."""

from __future__ import annotations

import base64

from tests.support.wire_harness import Script, install
from yunshu_engine.tokens import IMAGE_TOKEN_ESTIMATE

PNG = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    )
).decode()


def _image():
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": PNG},
    }


def _count(client, content):
    r = client.post(
        "/v1/messages/count_tokens",
        json={"model": "m", "messages": [{"role": "user", "content": content}]},
    )
    assert r.status_code == 200, r.text
    return r.json()["input_tokens"]


def test_image_estimate_is_added_per_image(monkeypatch):
    client, _ = install(monkeypatch, Script())
    text = {"type": "text", "text": "one two three"}
    base = _count(client, [text])
    assert IMAGE_TOKEN_ESTIMATE == 576
    with_one = _count(client, [text, _image()])
    with_two = _count(client, [text, _image(), _image()])
    # an image adds the estimate (the stand-in tokenizer renders its placeholder as at most a few words)
    assert IMAGE_TOKEN_ESTIMATE <= with_one - base < IMAGE_TOKEN_ESTIMATE + 10
    assert IMAGE_TOKEN_ESTIMATE <= with_two - with_one < IMAGE_TOKEN_ESTIMATE + 10


def test_list_content_counts_instead_of_failing(monkeypatch):
    client, _ = install(monkeypatch, Script())
    n = _count(
        client,
        [{"type": "text", "text": "alpha beta"}, {"type": "text", "text": "gamma"}],
    )
    assert n >= 3
