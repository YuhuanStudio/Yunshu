"""VLM media — subtype-less data:video → clean 400 + remote image size cap.

(HIGH): a subtype-less `data:video;base64,…` URL has no '/' in the header, so
  header.split("/")[1] raised IndexError — and unlike the image/audio paths this is NOT a
  ValueError, so it surfaced as an opaque 500 instead of a clean 400. Guarded the comma +
  defensive subtype split, mirroring the image/audio fixes. (Functional regression
  in test_vlm_video_failloud.py.)
(MEDIUM): _download_image had SSRF/redirect/timeout guards but NO size cap →
  shutil.copyfileobj streamed a multi-GB remote image_url to disk (then PIL into memory),
  bypassing the body-size middleware (out-of-band bytes). Added a Content-Length check +
  byte-count cap (YUNSHU_MEDIA_MAX_IMAGE_BYTES, default 25MB), and a size violation skips the
  insecure-SSL retry.
"""

from __future__ import annotations

import asyncio

import pytest

from yunshu_engine import engine, engine_media


def _bare_engine():
    return engine.Engine("/models/test")


def _video_msg(url):
    return [
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}}]}
    ]


def test_data_video_without_a_payload_separator_is_a_clean_value_error():
    with pytest.raises(ValueError, match="malformed data:video URL"):
        asyncio.run(
            _bare_engine()._video_file_paths(_video_msg("data:video/mp4;base64"))
        )


@pytest.mark.parametrize(
    "header,ext",
    [
        ("data:video;base64", "mp4"),
        ("data:video/webm;base64", "webm"),
        ("data:video/x-odd;base64", "mp4"),
    ],
)
def test_data_video_subtype_is_read_defensively(monkeypatch, header, ext):
    """A subtype-less data:video URL (no '/') used to raise IndexError (an opaque 500)."""
    eng, seen = _bare_engine(), []

    async def save(data, extension):
        seen.append(extension)
        return "/tmp/x." + extension

    monkeypatch.setattr(eng, "_save_base64_file", save)
    assert asyncio.run(eng._video_file_paths(_video_msg(f"{header},AAAA"))) == [
        "/tmp/x." + ext
    ]
    assert seen == [ext]


@pytest.mark.parametrize("insecure_ssl", [False, True])
def test_oversized_remote_image_is_rejected_without_a_second_download(
    monkeypatch, insecure_ssl
):
    """A size violation is final: the insecure-SSL retry must not re-download the oversized body."""
    calls = []

    async def download_to_file(url, path, **kw):
        calls.append(kw)
        raise ValueError("response exceeds the size limit (999 > 10 bytes)")

    async def resolve(url):
        return None

    monkeypatch.setattr(engine_media.netguard, "download_to_file", download_to_file)
    monkeypatch.setattr(engine_media, "_resolve_media_target", resolve)
    monkeypatch.setenv("YUNSHU_MEDIA_INSECURE_SSL", "true" if insecure_ssl else "false")
    monkeypatch.setenv("YUNSHU_MEDIA_MAX_IMAGE_BYTES", "10")
    eng = _bare_engine()
    with pytest.raises(ValueError, match="size limit"):
        asyncio.run(eng._download_image("https://example.test/huge.png"))
    assert len(calls) == 1 and calls[0]["max_bytes"] == 10
