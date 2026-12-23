# Original Yunshu code (no upstream).
"""Apple Vision OCR as an off-GPU backend of the OCR engine (``YUNSHU_AUX_PLACEMENT=ocr=ane`` or ``ocr=cpu``).

Vision is the operating system's own text recognition service, not a converted model and not Core ML code of ours: a
resident helper process (``native_vision/vision_ocr.swift``, compiled once with ``swiftc`` into the cache) reads one image
path per line and answers one JSON line. It is a different model from the GLM-OCR checkpoint (no layout, formula or table
tasks, no language model); the placement is a user option, never a default. ``ane`` lets Vision pick its compute unit;
``cpu`` sets ``usesCPUOnly``. ``describe_devices`` asks Vision which units it lists for text recognition.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import threading
from pathlib import Path
from typing import cast

from . import settings

SOURCE = Path(__file__).parent / "native_vision" / "vision_ocr.swift"


class VisionUnavailableError(RuntimeError):
    """Apple Vision OCR cannot run here (not macOS, no swiftc, the helper failed to build or start)."""


def default_cache() -> Path:
    return (
        settings.state_dir() / "cache" / "vision_ocr"
    )  # a few hundred KB; beside the other caches


def available() -> bool:
    return (
        platform.system() == "Darwin"
        and SOURCE.exists()
        and shutil.which("swiftc") is not None
    )


def build(cache: Path | None = None) -> Path:
    """Compile the helper once (source-addressed, atomic). Raises VisionUnavailableError."""
    if not available():
        raise VisionUnavailableError(
            "needs macOS with swiftc and the bundled helper source"
        )
    cache = cache or default_cache()
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        SOURCE.read_bytes() + platform.mac_ver()[0].encode()
    ).hexdigest()[:16]
    target = cache / f"vision_ocr-{digest}"
    if not target.exists():
        partial = target.with_suffix(".partial")
        r = subprocess.run(
            ["swiftc", "-O", "-o", str(partial), str(SOURCE)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if r.returncode != 0:
            raise VisionUnavailableError(
                f"swiftc failed: {r.stderr.strip().splitlines()[-1:]}"
            )
        partial.replace(target)
    return target


def describe_devices(cache: Path | None = None) -> dict:
    """The compute devices Vision lists for text recognition (macOS 14+), as the helper prints them."""
    out = subprocess.run(
        [str(build(cache)), "--devices"], capture_output=True, text=True, timeout=60
    )
    if out.returncode != 0:
        raise VisionUnavailableError(
            f"devices query failed: {out.stderr.strip()[:200]}"
        )
    return cast(dict, json.loads(out.stdout))


class VisionOcr:
    """A resident helper process; ``recognize`` is serialised (one image at a time)."""

    def __init__(
        self,
        cpu_only: bool = False,
        cache: Path | None = None,
        binary: Path | None = None,
    ):
        self._lock = threading.Lock()
        exe = binary or build(cache)
        try:
            self._p = subprocess.Popen(
                [str(exe), *(["--cpu"] if cpu_only else [])],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        except OSError as e:
            raise VisionUnavailableError(f"cannot start the Vision helper: {e}") from e

    def recognize(self, path: str, language: str | None = None) -> tuple[float, str]:
        """(recognise milliseconds, text) of one image file."""
        with self._lock:
            if (
                self._p.poll() is not None
                or self._p.stdin is None
                or self._p.stdout is None
            ):
                raise VisionUnavailableError("the Vision helper has exited")
            self._p.stdin.write(
                json.dumps({"path": path, "lang": _vision_language(language)}) + "\n"
            )
            self._p.stdin.flush()
            line = self._p.stdout.readline()
        if not line:
            raise VisionUnavailableError("the Vision helper closed its output")
        d = json.loads(line)
        if "error" in d:
            raise RuntimeError(f"Vision: {d['error']}")
        return float(d["ms"]), str(d["text"])

    def close(self) -> None:
        if self._p.poll() is None:
            self._p.kill()
            self._p.wait()


def _vision_language(language: str | None) -> str | None:
    """A BCP-47 hint for Vision: 'en' -> 'en-US', 'zh' -> 'zh-Hans', anything else is passed through."""
    if not language:
        return None
    base = {
        "en": "en-US",
        "zh": "zh-Hans",
        "ja": "ja-JP",
        "ko": "ko-KR",
        "fr": "fr-FR",
        "de": "de-DE",
        "es": "es-ES",
    }
    return base.get(language.lower(), language)
