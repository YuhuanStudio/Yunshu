"""YUNSHU_MEDIA_MAX_IMAGE_BYTES and YUNSHU_MEDIA_INSECURE_SSL reach the image download: the cap is the byte limit given to the guarded download, and the
verification-off retry happens only when the insecure flag is on and the failure is not a size violation (a loopback server cannot show this end to end:
the SSRF guard refuses it first, so these are the tests the two `setting:` coverage items point at)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_engine import engine as engine_mod  # noqa: E402
from yunshu_engine import settings
from yunshu_engine.engine import Engine  # noqa: E402


@pytest.fixture
def engine(monkeypatch):
    settings.clear_overrides()
    e = Engine.__new__(Engine)
    e._register_temp_file = lambda p: None

    async def resolve(url):
        return None

    monkeypatch.setattr(engine_mod, "_resolve_media_target", resolve)
    yield e
    settings.clear_overrides()


def run(engine, monkeypatch, errors):
    """Download with a stand-in guard that raises ``errors`` in order (None: succeed); returns the recorded keyword arguments."""
    calls = []
    queue = list(errors)

    async def download(url, dest, **kw):
        calls.append(kw)
        err = queue.pop(0) if queue else None
        if err is not None:
            raise err
        Path(dest).write_bytes(b"png")

    monkeypatch.setattr(engine_mod.netguard, "download_to_file", download)
    out = None
    try:
        out = asyncio.run(engine._download_image("https://example.org/a.png"))
    except ValueError as exc:
        return calls, exc, out
    return calls, None, out


def test_the_image_byte_cap_setting_is_the_limit_given_to_the_download(
    engine, monkeypatch
):
    calls, err, _ = run(engine, monkeypatch, [None])
    assert err is None and calls[0]["max_bytes"] == 25 * 1024 * 1024  # the default
    settings.set_override("YUNSHU_MEDIA_MAX_IMAGE_BYTES", 1234)
    calls, err, _ = run(engine, monkeypatch, [None])
    assert err is None and calls[0]["max_bytes"] == 1234


def test_an_ssl_failure_retries_without_verification_only_when_the_insecure_flag_is_on(
    engine, monkeypatch
):
    ssl = Exception("certificate verify failed")
    calls, err, _ = run(engine, monkeypatch, [ssl, None])
    assert (
        err is not None
        and "Cannot download image" in str(err)
        and [c["verify"] for c in calls] == [True]
    )  # off: one try, refused
    settings.set_override("YUNSHU_MEDIA_INSECURE_SSL", "true")
    calls, err, path = run(engine, monkeypatch, [ssl, None])
    assert (
        err is None and path and [c["verify"] for c in calls] == [True, False]
    )  # on: the second try has verification off


def test_a_size_violation_is_final_even_with_the_insecure_flag_on(engine, monkeypatch):
    settings.set_override("YUNSHU_MEDIA_INSECURE_SSL", "true")
    calls, err, _ = run(
        engine, monkeypatch, [Exception("download exceeds the size limit")]
    )
    assert err is not None and len(calls) == 1
