"""The five family-owned preprocessor classes live in their arch packages with unchanged bodies.

The digests are sha256 of ``ast.dump`` of each class body, computed from the pre-move ``model_preprocessor.py``
(docstrings included). The registry order is frozen from the same HEAD.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"

MOVED: dict[str, tuple[str, str]] = {
    "GLMOCRPreprocessor": (
        "arch/glm/preprocess.py",
        "cf219b5d15ee0f0e2079c6f7464b99468714dc84532d5746e26140b9ce84b619",
    ),
    "DeepSeekOCRPreprocessor": (
        "arch/deepseek/preprocess.py",
        "6cfbc424bbe92693602a1d462768f602bbbc0c5a876dd2fa7511a6073722ca8e",
    ),
    "InternVLImagePreprocessor": (
        "arch/internvl/preprocess.py",
        "2d3c87631ead78364a4309ed4667589c318420d2b674fbf338c14aed196428ad",
    ),
    "InternVLVideoPreprocessor": (
        "arch/internvl/preprocess.py",
        "f001a66068740a5228f30de111f5c0e06b73ab7a9eb258628c3f6bf1a2b9e846",
    ),
    "CohereVisionPreprocessor": (
        "arch/cohere/preprocess.py",
        "3c8b354692afd9dd6000d55a513d5b4e89f5a41832d9ac2d4065ed2beef484f5",
    ),
}

REGISTRY_ORDER = [
    "qwen3_omni",
    "cosyvoice",
    "qwen3_tts",
    "qwen3_asr",
    "llava",
    "qwen_vl",
    "wan_video",
    "glm_ocr",
    "deepseek_ocr",
    "whisper",
    "phi_vision",
    "internvl_video",
    "internvl",
    "cohere_vision",
    "ltx_video",
]


def _class_digest(path: Path, name: str) -> str | None:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            body = "\n".join(ast.dump(stmt) for stmt in node.body)
            return hashlib.sha256(body.encode()).hexdigest()
    return None


def test_moved_class_bodies_are_unchanged() -> None:
    for name, (rel, digest) in MOVED.items():
        path = PY / rel
        assert path.exists(), f"{rel} is missing"
        assert _class_digest(path, name) == digest, f"{name} body changed in {rel}"


def test_registry_keeps_family_order() -> None:
    from yunshu_engine.model_preprocessor import PreprocessorRegistry

    registry = PreprocessorRegistry()
    assert list(registry._preprocessors) == REGISTRY_ORDER
