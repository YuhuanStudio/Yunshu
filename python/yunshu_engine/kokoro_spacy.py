"""Install the pinned English language resource without invoking pip in the server."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import queue
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

from . import settings

_URL = "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
_SHA256 = "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
_lock = threading.Lock()
_failure_until = 0.0
_failure_message = ""
_DEADLINE = 120.0
_COOLDOWN = 180.0


def _ensure_english_model() -> None:
    global _failure_until, _failure_message
    with _lock:
        if importlib.util.find_spec("en_core_web_sm") is not None:
            return
        root = Path(str(settings.get("YUNSHU_TTS_CACHE_DIR"))).expanduser()
        dest = root / "en_core_web_sm-3.8.0"
        if not dest.is_dir():
            if time.monotonic() < _failure_until:
                raise ImportError(_failure_message)
            try:
                deadline = time.monotonic() + _DEADLINE
                root.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=root) as temp:
                    temp_path = Path(temp)
                    wheel = temp_path / "model.whl"
                    digest = hashlib.sha256()
                    with (
                        urllib.request.urlopen(_URL, timeout=30) as response,
                        wheel.open("wb") as output,
                    ):
                        while True:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("download deadline exceeded")
                            # HTTPResponse.read1 returns after one socket read. Bound that read
                            # by the remaining wall-clock budget as well.
                            raw = getattr(getattr(response, "fp", None), "raw", None)
                            sock = getattr(raw, "_sock", None)
                            if sock is not None:
                                sock.settimeout(
                                    min(30.0, max(0.001, deadline - time.monotonic()))
                                )
                            block = (
                                response.read1(65536)
                                if hasattr(response, "read1")
                                else response.read(65536)
                            )
                            if not block:
                                break
                            digest.update(block)
                            output.write(block)
                    if digest.hexdigest() != _SHA256:
                        raise ValueError("download SHA-256 mismatch")
                    unpacked = temp_path / "unpacked"
                    unpacked.mkdir()
                    with zipfile.ZipFile(wheel) as archive:
                        for member in archive.infolist():
                            if (
                                not (unpacked / member.filename)
                                .resolve()
                                .is_relative_to(unpacked.resolve())
                            ):
                                raise ValueError("invalid wheel path")
                        archive.extractall(unpacked)
                    try:
                        os.rename(unpacked, dest)
                    except OSError:
                        if not dest.is_dir():
                            raise
            except Exception as exc:
                _failure_message = f"Kokoro English model unavailable: {exc}. Install with: uv pip install --no-deps '{_URL}'"
                _failure_until = time.monotonic() + _COOLDOWN
                raise ImportError(_failure_message) from exc
        sys.path.insert(0, str(dest))


def ensure_english_model() -> None:
    """Bound the entire operation, including connection and response headers."""
    global _failure_until, _failure_message
    if importlib.util.find_spec("en_core_web_sm") is not None:
        return
    root = Path(str(settings.get("YUNSHU_TTS_CACHE_DIR"))).expanduser()
    if (
        not (root / "en_core_web_sm-3.8.0").is_dir()
        and time.monotonic() < _failure_until
    ):
        raise ImportError(_failure_message)
    result: queue.Queue[Exception | None] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            _ensure_english_model()
        except Exception as exc:
            result.put(exc)
        else:
            result.put(None)

    threading.Thread(target=run, daemon=True, name="kokoro-resource").start()
    try:
        error = result.get(timeout=_DEADLINE)
    except queue.Empty as exc:
        _failure_message = f"Kokoro English model unavailable: download deadline exceeded. Install with: uv pip install --no-deps '{_URL}'"
        _failure_until = time.monotonic() + _COOLDOWN
        raise ImportError(_failure_message) from exc
    if error is not None:
        raise error


def check_english_model() -> None:
    """Do not download from the model execution thread."""
    if importlib.util.find_spec("en_core_web_sm") is None:
        raise ImportError("Kokoro English model was not prepared before synthesis")
