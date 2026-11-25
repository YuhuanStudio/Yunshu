"""The OpenAI bare-string image_url ({"image_url": "https://..."}) through the real chat route and the engine's
image extraction. A client SDK sends the string form; reading .get("url") on it was an opaque 500."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine
from tests.support.gateway_registry import set_engine
from yunshu_gateway.main import create_app


def _chat(monkeypatch, image_url):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    set_engine(loaded_engine("m"))
    try:
        return TestClient(create_app(), raise_server_exceptions=False).post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this"},
                            {"type": "image_url", "image_url": image_url},
                        ],
                    }
                ],
            },
        )
    finally:
        set_engine(None)


def test_a_bare_string_image_url_reaches_the_ssrf_check_not_a_500(monkeypatch):
    r = _chat(monkeypatch, "http://127.0.0.1/cat.png")
    assert r.status_code == 400, r.text
    assert "SSRF" in r.text


def test_the_object_form_gets_the_same_answer(monkeypatch):
    r = _chat(monkeypatch, {"url": "http://127.0.0.1/cat.png"})
    assert r.status_code == 400 and "SSRF" in r.text


def test_engine_extraction_takes_the_bare_string_and_the_object_form():
    eng = loaded_engine("m")
    seen = []

    async def download(url):
        seen.append(url)
        return "/tmp/" + url.rsplit("/", 1)[-1]

    eng._download_image = download
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": "https://example.com/a.png"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/b.png"},
                },
            ],
        }
    ]
    paths = asyncio.run(eng._extract_images(messages))
    assert seen == ["https://example.com/a.png", "https://example.com/b.png"]
    assert paths == ["/tmp/a.png", "/tmp/b.png"]


def test_engine_extraction_rejects_a_non_string_non_object_image_url():
    import pytest

    eng = loaded_engine("m")
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": 5}]}]
    with pytest.raises(ValueError):
        asyncio.run(eng._extract_images(messages))


def test_data_audio_url_without_a_subtype_defaults_to_wav():
    import pytest

    eng = loaded_engine("m")
    saved = []

    async def save(data, fmt):
        saved.append((data, fmt))
        return "/tmp/x"

    eng._save_base64_audio = save

    def run(url):
        msgs = [
            {
                "role": "user",
                "content": [{"type": "audio_url", "audio_url": {"url": url}}],
            }
        ]
        return asyncio.run(eng._extract_audio(msgs))

    run(
        "data:audio;base64,AAAA"
    )  # no '/' in the header: used to raise IndexError (a 500)
    run("data:audio/mp3;base64,BBBB")
    assert saved == [("AAAA", "wav"), ("BBBB", "mp3")]
    with pytest.raises(ValueError, match="payload separator"):
        run("data:audio/wav")
