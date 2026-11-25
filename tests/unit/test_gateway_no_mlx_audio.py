"""The gateway never imports mlx-audio: the Silero VAD loader lives in the engine (yunshu_engine.vad)."""

from __future__ import annotations

import ast
from pathlib import Path

GATEWAY = Path(__file__).resolve().parents[2] / "python" / "yunshu_gateway"


def test_no_gateway_module_imports_mlx_audio():
    bad = []
    for path in GATEWAY.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            if any(n == "mlx_audio" or n.startswith("mlx_audio.") for n in names):
                bad.append(f"{path.relative_to(GATEWAY)}:{node.lineno}")
    assert not bad, bad


def test_silero_loader_is_the_engine_one(monkeypatch):
    import yunshu_engine.vad as engine_vad
    from yunshu_gateway.realtime import vad

    seen = []
    monkeypatch.setattr(engine_vad, "load_silero", lambda m: seen.append(m) or "model")
    monkeypatch.setattr(vad, "_silero_vad", None)
    monkeypatch.setattr(vad, "_silero_vad_enabled", lambda: True)
    assert vad._get_silero_vad() == "model" and len(seen) == 1


def test_no_gateway_module_references_the_mlx_executor():
    """Gateway code runs MLX work through yunshu_engine.engine_work (run_engine_work / run_unowned); only the
    engine package knows the executor module."""
    bad = [
        str(p.relative_to(GATEWAY))
        for p in GATEWAY.rglob("*.py")
        if "mlx_executor" in p.read_text() or "get_mlx_executor" in p.read_text()
    ]
    assert not bad, bad
