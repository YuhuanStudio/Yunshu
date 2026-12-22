"""MS-016: every non-LLM engine is admitted through MemoryLedger.request with its own estimate, or is named here as
exempt with the reason; a new modality engine without either fails (an unestimated request is only counted as GPU-busy,
so it could OOM instead of being held or refused). mlx-free: read from source."""

from __future__ import annotations

import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"

# class -> why it declares no workspace_bytes
EXEMPT = {
    "EncoderEmbeddingEngine": "one encoder forward per text; no measured working-set formula yet",
    "OCREngine": "decodes through an Engine: its generations are rows of the LLM runner, admitted by its MemoryGate",
    "DecisionEngine": "one encoder forward over a short prompt (Clef): counted as GPU-busy, no measured working-set formula yet",
}


def _engines() -> dict[str, bool]:
    """class name -> (it or a base below ModalityEngine) defines workspace_bytes, for every ModalityEngine subclass."""
    classes: dict[str, tuple[list[str], bool]] = {}
    for path in ENGINE.glob("*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                has = any(
                    isinstance(n, ast.FunctionDef) and n.name == "workspace_bytes"
                    for n in node.body
                )
                classes[node.name] = ([ast.unparse(b) for b in node.bases], has)

    def walk(name: str) -> tuple[bool, bool]:  # (is a modality engine, has an estimate)
        if name == "ModalityEngine":
            return True, False
        bases, has = classes.get(name, ([], False))
        is_engine = False
        for b in bases:
            if b in classes or b == "ModalityEngine":
                e, h = walk(b)
                is_engine, has = is_engine or e, has or h
        return is_engine, has

    return {n: walk(n)[1] for n in classes if n != "ModalityEngine" and walk(n)[0]}


def test_every_modality_engine_has_an_estimate_or_a_named_exemption():
    engines = _engines()
    assert {
        "ImageGenEngine",
        "TTSEngine",
        "ASREngine",
        "VLEmbeddingEngine",
        "TextScoringEngine",
    } <= set(engines)
    missing = sorted(n for n, has in engines.items() if not has and n not in EXEMPT)
    assert not missing, f"no workspace_bytes and not exempt (MS-016): {missing}"
    stale = sorted(n for n in EXEMPT if engines.get(n, False) or n not in engines)
    assert not stale, (
        f"exemption outdated (the engine now has an estimate or is gone): {stale}"
    )
