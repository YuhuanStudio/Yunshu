"""Sentence embeddings from an encoder checkpoint (BERT / XLM-R / ModernBERT: bge, e5, MiniLM, gte) over mlx-vlm's
encoder classes, pooled as the checkpoint's sentence-transformers ``1_Pooling/config.json`` says (B-018)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from . import remote_code
from .exceptions import ModelLoadError
from .modality_engine import ModalityEngine
from .text_embedder import _pooling_from_spec

logger = logging.getLogger(__name__)

_POOL = {"CLS": "cls", "MEAN": "mean", "LAST": "lasttoken"}


# the parts of a sentence-transformers pipeline this engine runs; anything else changes the vector space
_MODULES = ("Transformer", "Pooling", "Normalize")


def _refuse_unknown_modules(path: Path) -> None:
    listed = path / "modules.json"
    if not listed.is_file():
        return
    extra = sorted(
        {
            str(m.get("type", "?")).rsplit(".", 1)[-1]
            for m in json.loads(listed.read_text())
        }
        - set(_MODULES)
    )
    if extra:
        raise ModelLoadError(
            f"this sentence model has {', '.join(extra)} after its encoder (modules.json), which is not implemented: "
            "its vectors would be in the wrong space",
            model_name=path.name,
        )


class EncoderEmbeddingEngine(ModalityEngine):
    modality = "embedding"

    def __init__(self, model_path: str, config: Any = None) -> None:
        super().__init__(model_path)
        self._config = json.loads((Path(model_path) / "config.json").read_text())
        spec = Path(model_path) / "1_Pooling" / "config.json"
        self.pooling = _pooling_from_spec(str(spec)) if spec.is_file() else "MEAN"
        _refuse_unknown_modules(Path(model_path))
        # sentence-transformers cuts its inputs here, often shorter than the encoder could take (MiniLM: 256 of 512)
        cut = Path(model_path) / "sentence_bert_config.json"
        self.max_seq_length = (
            int(json.loads(cut.read_text()).get("max_seq_length") or 0)
            if cut.is_file()
            else 0
        )
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self) -> None:
        from mlx_vlm.encoder_loader import load_encoder_model
        from transformers import AutoTokenizer

        from .arch.formats.engine_kind import ENCODER_MODEL_REMAP

        model = load_encoder_model(
            Path(self._model_path),
            model_remapping=ENCODER_MODEL_REMAP,
            config=self._config,
            strict=True,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_path, trust_remote_code=remote_code.trusted()
        )
        self._model = model

    def workspace_bytes(self, entry: str, params: dict) -> int:
        """The working set of the longest text: each text is its own forward, so a batch needs no more."""
        from .workspace_estimates import encoder_bytes

        hidden = int(self._config.get("hidden_size") or 0)
        return encoder_bytes(hidden, params.get("texts") or ())

    def _release(self) -> None:
        self._model = self._tokenizer = None

    def _vectors(
        self, texts: list[str], pooling: str, normalize: bool
    ) -> list[list[float]]:
        import mlx.core as mx
        from mlx_vlm.models.pooling import pool_by_config

        from .scoring_engine import scoring_max_length

        if self._model is None:
            raise RuntimeError("Engine not started")
        limit = scoring_max_length(self._config, self._tokenizer.model_max_length)
        if self.max_seq_length > 0:
            limit = min(limit, self.max_seq_length)
        out: list[list[float]] = []
        for text in texts:  # one forward per text: no padding, so no mask to get wrong
            enc = self._tokenizer(text, truncation=True, max_length=limit)
            inputs = {
                k: mx.array([v])
                for k, v in enc.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")
            }
            hidden = self._model(**inputs).last_hidden_state.astype(mx.float32)
            pooled = pool_by_config(
                hidden, inputs["attention_mask"], {"pooling_mode": _POOL[pooling]}
            )[0]
            if normalize:
                pooled = pooled / mx.sqrt(mx.sum(pooled * pooled) + 1e-12)
            out.append(pooled.tolist())
        return out

    def release_batch(self) -> None:
        """Once a request's texts are done: give the batch's buffers back. Per slice it would also empty the pool
        the chat model reuses between two of them."""
        from .mlx_executor import sync_and_clear_cache

        sync_and_clear_cache()

    def embed(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        """Runs on the MLX thread (the embeddings route slices the batch)."""
        return self._vectors(texts, self.pooling, normalize)

    def pool(self, texts: list[str], pooling_type: str = "MEAN") -> list[list[float]]:
        return self._vectors(texts, pooling_type.upper(), False)
