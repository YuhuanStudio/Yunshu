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
        self._heads: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self) -> None:
        from mlx_vlm.encoder_loader import load_encoder_model
        from transformers import AutoTokenizer

        from .arch.formats.engine_kind import ENCODER_MODEL_REMAP
        from .bge_m3 import HEADS, encoder_checkpoint, load_head

        path = Path(self._model_path)
        heads = {
            task: load_head(path, name, int(self._config["hidden_size"]))
            for task, name in HEADS.items()
        }
        with encoder_checkpoint(path) as checkpoint:
            model = load_encoder_model(
                checkpoint,
                model_remapping=ENCODER_MODEL_REMAP,
                config=self._config,
                strict=True,
            )
        model.model_path = path
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_path, trust_remote_code=remote_code.trusted()
        )
        self._model = model
        self._heads = heads

    def workspace_bytes(self, entry: str, params: dict) -> int:
        """The working set of the longest text: each text is its own forward, so a batch needs no more."""
        from .workspace_estimates import encoder_bytes

        hidden = int(self._config.get("hidden_size") or 0)
        return encoder_bytes(hidden, params.get("texts") or ())

    def _release(self) -> None:
        self._model = self._tokenizer = None
        self._heads.clear()

    def _tokenize(self, text: str):
        from .scoring_engine import scoring_max_length

        limit = scoring_max_length(self._config, self._tokenizer.model_max_length)
        if self.max_seq_length > 0:
            limit = min(limit, self.max_seq_length)
        return self._tokenizer(text, truncation=True, max_length=limit)

    def _encode(self, text: str):
        import mlx.core as mx

        if self._model is None:
            raise RuntimeError("Engine not started")
        enc = self._tokenize(text)
        inputs = {
            k: mx.array([v])
            for k, v in enc.items()
            if k in ("input_ids", "attention_mask", "token_type_ids")
        }
        hidden = self._model(**inputs).last_hidden_state.astype(mx.float32)
        return enc["input_ids"], inputs, hidden

    def token_pool(self, texts: list[str], task: str) -> list:
        """vLLM BgeM3 tasks: sparse scores without BOS/EOS; ColBERT without BOS only."""
        import mlx.core as mx

        from .bge_m3 import HEADS

        name = HEADS[task]
        head = self._heads.get(task)
        if head is None:
            raise ValueError(
                f"{task} requires missing {name} head (.pt or .safetensors)"
            )
        w, b = head
        out = []
        for text in texts:
            ids, _, hidden = self._encode(text)
            projected = hidden[0] @ w.T + b
            start = int(bool(ids) and ids[0] == self._config.get("bos_token_id"))
            end = len(ids)
            if task == "token_classify":
                if ids and ids[-1] == self._config.get("eos_token_id"):
                    end -= 1
                values = mx.maximum(projected[:, 0], 0)
            else:
                norms = mx.sqrt(mx.sum(projected * projected, axis=-1, keepdims=True))
                values = projected / mx.maximum(norms, 1e-12)
            out.append(values[start:end].tolist())
        return out

    def pooling_token_count(self, texts: list[str]) -> int:
        """Tokens actually admitted to the encoder, including boundary tokens."""
        return sum(len(self._tokenize(text)["input_ids"]) for text in texts)

    def sparse(self, texts: list[str]) -> list[dict[int, float]]:
        """Lexical representation for local retrieval; HTTP retains vLLM's token-score format."""
        from .bge_m3 import lexical_weights

        scores = self.token_pool(texts, "token_classify")
        out = []
        for text, values in zip(texts, scores, strict=True):
            # Same truncation and boundaries, without a second encoder forward.
            ids = self._tokenize(text)["input_ids"]
            if ids and ids[0] == self._config.get("bos_token_id"):
                ids = ids[1:]
            if ids and ids[-1] == self._config.get("eos_token_id"):
                ids = ids[:-1]
            out.append(
                lexical_weights(ids, values, set(self._tokenizer.all_special_ids))
            )
        return out

    def _vectors(
        self, texts: list[str], pooling: str, normalize: bool
    ) -> list[list[float]]:
        import mlx.core as mx
        from mlx_vlm.models.pooling import pool_by_config

        out: list[list[float]] = []
        for text in texts:  # one forward per text: no padding, so no mask to get wrong
            _, inputs, hidden = self._encode(text)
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
