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


def test_no_gateway_module_reaches_for_the_mlx_executor():
    """Routers run MLX work through yunshu_engine.mlx_executor.run_on_mlx, not by submitting to the executor themselves."""
    bad = [
        str(p.relative_to(GATEWAY))
        for p in GATEWAY.rglob("*.py")
        if "get_mlx_executor" in p.read_text()
    ]
    assert not bad, bad


def test_only_engine_less_gateway_code_uses_the_bare_executor():
    """Work on a served model goes through the owning engine's run_on_mlx (its in-flight count covers the
    call, so an unload cannot race it). The bare run_on_mlx stays only where no resident engine owns the work:
    loading a model, the realtime Silero VAD, the cross-engine cache snapshot / idle-gated clear, and the
    engine-less fallback of embedding_backend.engine_run_on_mlx."""
    allowed = {
        "embedding_backend.py",
        "realtime/executor.py",
        "routers/models.py",
        "routers/yunshu/cache.py",
    }
    import re

    bare = re.compile(r"mlx_executor import (?:\(\s*)?run_on_mlx")
    bad = [
        str(p.relative_to(GATEWAY))
        for p in GATEWAY.rglob("*.py")
        if bare.search(p.read_text()) and str(p.relative_to(GATEWAY)) not in allowed
    ]
    assert not bad, bad
