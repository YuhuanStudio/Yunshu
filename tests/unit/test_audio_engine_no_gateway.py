"""The audio engines work with the gateway package blocked (no engine -> gateway import)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = textwrap.dedent(
    """
    import sys

    class Block:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[-1] == "yunshu_gateway" or "yunshu_gateway" in name.split("."):
                raise ImportError("blocked: " + name)
            return None

    sys.meta_path.insert(0, Block())
    from yunshu_engine import tts_engine as a

    assert a.list_voices() == list(a.DEFAULT_VOICES)
    t = a.TTSEngine("x")
    t._model = type("M", (), {"voices": ["v1", "v2"]})()
    assert a.list_voices([t]) == ["v1", "v2"]
    assert not any(m.split(".")[-1] == "yunshu_gateway" or ".yunshu_gateway." in m
                   for m in sys.modules)
    print("ok")
    """
)


def test_audio_engine_loads_and_serves_voices_without_gateway():
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=ROOT,
        env={"PYTHONPATH": f"{ROOT}/python", "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
