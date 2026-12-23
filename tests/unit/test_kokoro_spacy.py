import hashlib
import io
import sys
import zipfile

import pytest

from yunshu_engine import kokoro_spacy as resource


def test_resource_download_is_verified_and_cached(tmp_path, monkeypatch):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as wheel:
        wheel.writestr("en_core_web_sm/__init__.py", "version = 1")
        wheel.writestr(
            "en_core_web_sm-3.8.0.dist-info/METADATA",
            "Name: en-core-web-sm\nVersion: 3.8.0\n",
        )
    content = data.getvalue()
    monkeypatch.setattr(resource.settings, "get", lambda name: str(tmp_path))
    monkeypatch.setattr(resource.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(resource, "_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(
        resource.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(content)
    )
    monkeypatch.setattr(sys, "path", sys.path[:])
    resource.ensure_english_model()
    assert (tmp_path / "en_core_web_sm-3.8.0/en_core_web_sm/__init__.py").is_file()
    monkeypatch.setattr(
        resource.urllib.request,
        "urlopen",
        lambda *a, **k: pytest.fail("downloaded twice"),
    )
    resource.ensure_english_model()


def test_resource_network_failure_gives_install_command(tmp_path, monkeypatch):
    monkeypatch.setattr(resource.settings, "get", lambda name: str(tmp_path))
    monkeypatch.setattr(resource.importlib.util, "find_spec", lambda name: None)

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(resource.urllib.request, "urlopen", offline)
    with pytest.raises(ImportError, match="offline.*uv pip install"):
        resource.ensure_english_model()
    assert not (tmp_path / "en_core_web_sm-3.8.0").exists()


def test_failure_cools_down_and_can_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(resource.settings, "get", lambda name: str(tmp_path))
    monkeypatch.setattr(resource.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(resource, "_failure_until", 0.0)
    clock = [100.0]
    monkeypatch.setattr(resource.time, "monotonic", lambda: clock[0])
    calls = []

    def offline(*args, **kwargs):
        calls.append(1)
        raise OSError("offline")

    monkeypatch.setattr(resource.urllib.request, "urlopen", offline)
    for _ in range(2):
        with pytest.raises(ImportError, match="offline"):
            resource.ensure_english_model()
    assert len(calls) == 1
    clock[0] += resource._COOLDOWN + 1
    with pytest.raises(ImportError, match="offline"):
        resource.ensure_english_model()
    assert len(calls) == 2


def test_download_deadline_stops_trickling_response(tmp_path, monkeypatch):
    monkeypatch.setattr(resource.settings, "get", lambda name: str(tmp_path))
    monkeypatch.setattr(resource.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(resource, "_failure_until", 0.0)
    clock = [0.0]
    monkeypatch.setattr(resource.time, "monotonic", lambda: clock[0])

    class Trickle(io.BytesIO):
        def read1(self, size):
            clock[0] += 1
            return b"x"

    monkeypatch.setattr(resource, "_DEADLINE", 3)
    monkeypatch.setattr(resource.urllib.request, "urlopen", lambda *a, **k: Trickle())
    with pytest.raises(ImportError, match="deadline"):
        resource.ensure_english_model()


@pytest.mark.asyncio
async def test_kokoro_preflight_only_for_english(monkeypatch):
    from yunshu_engine.tts_engine import TTSEngine

    class Kokoro:
        __module__ = "mlx_audio.tts.models.kokoro.kokoro"

        def generate(self, text, lang_code="a"):
            pass

    engine = object.__new__(TTSEngine)
    engine._model = Kokoro()
    calls = []
    monkeypatch.setattr(resource, "ensure_english_model", lambda: calls.append(1))
    await engine.prepare_language("你好", "zf_xiaobei", "zh")
    assert calls == []
    await engine.prepare_language("hello", "af_heart", "en")
    assert calls == [1]


def test_concurrent_process_install_rename_collision_is_accepted(tmp_path, monkeypatch):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as wheel:
        wheel.writestr("en_core_web_sm/__init__.py", "version = 1")
    content = data.getvalue()
    monkeypatch.setattr(resource.settings, "get", lambda name: str(tmp_path))
    monkeypatch.setattr(resource.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(resource, "_failure_until", 0.0)
    monkeypatch.setattr(resource, "_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(
        resource.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(content)
    )
    monkeypatch.setattr(sys, "path", sys.path[:])

    def another_process_won(src, dest):
        dest.mkdir()
        (dest / "en_core_web_sm").mkdir()
        raise OSError(66, "Directory not empty")

    monkeypatch.setattr(resource.os, "rename", another_process_won)
    resource.ensure_english_model()
    assert (tmp_path / "en_core_web_sm-3.8.0").is_dir()


def test_deadline_covers_blocked_connection_and_cools_down(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr(resource.settings, "get", lambda name: str(tmp_path))
    monkeypatch.setattr(resource.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(resource, "_failure_until", 0.0)
    monkeypatch.setattr(resource, "_DEADLINE", 0.05)
    released = threading.Event()
    entered = threading.Event()
    calls = []

    def blocked(*args, **kwargs):
        calls.append(1)
        entered.set()
        released.wait(2)
        raise OSError("offline")

    monkeypatch.setattr(resource.urllib.request, "urlopen", blocked)
    try:
        with pytest.raises(ImportError, match="deadline"):
            resource.ensure_english_model()
        assert entered.is_set()
        with pytest.raises(ImportError, match="deadline"):
            resource.ensure_english_model()
        assert len(calls) == 1
    finally:
        released.set()
