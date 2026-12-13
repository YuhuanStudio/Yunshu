# Original Yunshu code (no upstream).
"""Embeddings on the native ANE (``YUNSHU_AUX_PLACEMENT=embedding=ane``): one lazily built service per checkpoint.

BERT / XLM-R sentence encoders (CLS or mean pooling, from the checkpoint's sentence-transformers spec) run on the packed encoder
programs; Qwen3-Embedding runs on the Qwen3 decoder programs when ``QWEN3_VALIDATED`` says the device path met its bar. A checkpoint
the native path cannot run is answered with a typed reason (``refusal``) and stays on the GPU: never a silent fallback.
fp16 on the device is lossy against the GPU path, so this is an option, never a default.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import cast

from . import small_models as sm

# SPEC-31: the Qwen3 decoder program on the device matched the fp32 host embeddings at cos >= 0.9995 on 12 texts (28 layers, one
# program, calibrated RMSNorm scales); the GPU-path recall@10 is in the window cells (rsi/READY-S31.md). Lossy (fp16): an option only.
QWEN3_VALIDATED = True

_services: dict[str, NativeEmbedService] = {}
_lock = threading.Lock()


def _config(path: str) -> dict:
    return cast(dict, json.loads((Path(path) / "config.json").read_text()))


def _pooling(path: str) -> str:
    from ..text_embedder import _pooling_from_spec

    spec = Path(path) / "1_Pooling" / "config.json"
    return _pooling_from_spec(str(spec)) if spec.is_file() else "MEAN"


def refusal(path: str | None) -> str | None:
    """Why the native path cannot serve this checkpoint, or None."""
    if not path or not (Path(path) / "config.json").is_file():
        return "native_embedding_needs_a_local_checkpoint"
    if not sm.available():
        return "native_ane_needs_apple_silicon_macos_with_clang"
    cfg = _config(path)
    kind = cfg.get("model_type")
    archs = " ".join(cfg.get("architectures", []))
    if (
        kind in ("bert", "roberta", "xlm-roberta")
        and "SequenceClassification" not in archs
    ):
        try:
            pooling = _pooling(path)
        except ValueError:
            return "unreadable_pooling_spec"
        return (
            None
            if pooling in ("MEAN", "CLS")
            else f"pooling_{pooling.lower()}_has_no_native_program"
        )
    if kind == "qwen3" and "embedding" in path.lower():
        return None if QWEN3_VALIDATED else "qwen3_native_program_not_validated"
    return f"no_native_program_for_{kind}"


class NativeEmbedService:
    """The compiled programs of one checkpoint; ``embed`` blocks (run it on the ANE worker)."""

    def __init__(self, path: str):
        why = refusal(path)
        if why:
            raise sm.UnavailableError(why)
        cache = sm.default_cache()
        cache.mkdir(parents=True, exist_ok=True)
        if _config(path).get("model_type") == "qwen3":
            self._model: sm.EncoderEmbedder | sm.Qwen3Ane = sm.Qwen3Ane(
                path, "embed", cache
            )
            self._qwen = True
        else:
            self._model = sm.EncoderEmbedder(path, cache, pooling=_pooling(path))
            self._model.warm()
            self._qwen = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        return cast(list[list[float]], self._model.embed_texts(texts).tolist())

    def close(self) -> None:
        self._model.close()


def service_for(path: str) -> NativeEmbedService:
    with _lock:
        svc = _services.get(path)
        if svc is None:
            svc = _services[path] = NativeEmbedService(path)
        return svc


def shutdown() -> None:
    with _lock:
        for svc in _services.values():
            svc.close()
        _services.clear()
