"""A clean checkout installs exactly the vocabulary fixture and never publishes a partial download."""

import hashlib
import io
import urllib.request

import pytest

from tests.support import cpu_models


@pytest.mark.parametrize("matches", [True, False])
def test_download_is_verified_before_replacing_the_fixture(
    tmp_path, monkeypatch, matches
):
    dst = tmp_path / "cache" / "qwen.gguf"
    dst.parent.mkdir()
    dst.write_bytes(b"previous complete fixture")
    body = b"new complete fixture"
    monkeypatch.setattr(cpu_models, "DEFAULT_GGUF", dst)
    monkeypatch.setattr(
        cpu_models,
        "GGUF_SHA256",
        hashlib.sha256(body if matches else b"wrong").hexdigest(),
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))
    if matches:
        assert cpu_models.fetch_qwen_vocab() == dst
        assert dst.read_bytes() == body
    else:
        with pytest.raises(ValueError, match="checksum mismatch"):
            cpu_models.fetch_qwen_vocab()
        assert dst.read_bytes() == b"previous complete fixture"
    assert list(dst.parent.glob("*.part")) == []
