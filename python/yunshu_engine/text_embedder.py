from __future__ import annotations

"""Sentence embeddings and pooled hidden states over a text-only mlx-lm model (/v1/embeddings and
the scoring routes served by a chat checkpoint). The model runs unmodified; the pooling
(MEAN | CLS | LAST) comes from the checkpoint's sentence-transformers config."""

import json
import logging
from pathlib import Path
from typing import Any, cast

from .exceptions import ModelLoadError

logger = logging.getLogger(__name__)


class _PoolingSpecError(ValueError):
    """A sentence-transformers pooling spec is present but unreadable or names a mode this engine does not run."""


# sentence-transformers' Pooling spec names a mode as ``pooling_mode_<key>: true`` or, in newer releases, as
# ``pooling_mode: <name>``
_POOLING_NAMES = {
    "cls": "CLS",
    "cls_token": "CLS",
    "mean": "MEAN",
    "mean_tokens": "MEAN",
    "lasttoken": "LAST",
}
# the parts of a sentence-transformers pipeline this engine runs; anything else changes the vector space
_MODULES = ("Transformer", "Pooling", "Normalize")


def _pooling_from_spec(path: str) -> str:
    """MEAN | CLS | LAST from a ``1_Pooling/config.json``. A spec that is corrupt, asks for another mode (max,
    sqrt-length mean, weighted mean) or for several concatenated is refused: serving it with another pooling returns
    vectors in the wrong space."""
    try:
        d = json.loads(Path(path).read_text())
        if not isinstance(d, dict):
            raise ValueError("expected an object")
        named = d.get("pooling_mode")
    except (OSError, ValueError, AttributeError) as exc:
        raise _PoolingSpecError(f"{path}: unreadable pooling spec ({exc})") from exc
    if named is not None:
        if not isinstance(named, (str, list)) or (
            isinstance(named, list) and not all(isinstance(m, str) for m in named)
        ):
            raise _PoolingSpecError(f"{path}: pooling_mode is not supported")
        modes = [named] if isinstance(named, str) else named
    else:
        modes = [
            k.removeprefix("pooling_mode_")
            for k, on in d.items()
            if k.startswith("pooling_mode_") and on is True
        ]
    unknown = [m for m in modes if m not in _POOLING_NAMES]
    if unknown or len(modes) > 1:
        what = ", ".join(f"pooling_mode_{m}" for m in unknown or modes)
        raise _PoolingSpecError(f"{path}: {what} is not supported")
    return _POOLING_NAMES[modes[0]] if modes else "MEAN"


def _refuse_unknown_modules(path: Path) -> None:
    listed = path / "modules.json"
    if not listed.is_file():
        return
    try:
        modules = json.loads(listed.read_text())
        if not isinstance(modules, list) or not all(
            isinstance(m, dict) and isinstance(m.get("type"), str) for m in modules
        ):
            raise ValueError("expected a list of module descriptions")
    except (OSError, ValueError) as exc:
        raise ModelLoadError(
            f"unreadable sentence model modules.json ({exc})", model_name=path.name
        ) from exc
    extra = sorted({m["type"].rsplit(".", 1)[-1] for m in modules} - set(_MODULES))
    if extra:
        raise ModelLoadError(
            f"this sentence model has {', '.join(extra)} after its encoder (modules.json), which is not implemented: "
            "its vectors would be in the wrong space",
            model_name=path.name,
        )


class TextEmbedder:
    """``embed`` / ``pool`` over one loaded mlx-lm model; Engine hands them out as its own."""

    _loaded = True

    def __init__(self, model: Any, tokenizer: Any, model_name: str) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self.model_name = model_name

    def _resolve_embedding_pooling(self) -> str:
        """The model's intended sentence-embedding pooling: MEAN | CLS | LAST.

        embed() hardcoded MEAN, but CLS-pooled models (the BGE
        family — BAAI/bge-*) are trained to use the CLS token; mean-pooling them yields
        vectors in the wrong pooling space (degraded retrieval). Detect via the
        sentence-transformers `1_Pooling/config.json` shipped in the model dir. Defaults
        to MEAN whenever the dir/config is absent → ZERO regression for the
        mean-pooled models (E5/Nomic/GTE) already served. Cached per engine.
        """
        cached = getattr(self, "_embed_pooling", None)
        if cached is not None:
            return cast(str, cached)
        pooling = "MEAN"
        try:
            import os as _os

            cand = self.model_name if isinstance(self.model_name, str) else ""
            # Resolve a HF repo id (e.g. "BAAI/bge-base-en-v1.5") to its local
            # snapshot before looking for 1_Pooling/config.json. The old code joined the RAW
            # name → "BAAI/bge-base-en-v1.5/1_Pooling/config.json", a relative path that never
            # exists on disk → isfile False → every repo-id-served model fell through to MEAN.
            # That silently MEAN-pooled CLS-trained BGE models (the exact bug this fix
            # targets), only working if the operator passed an explicit local dir. Mirror the
            # engine's own load-path resolution (line 1203-1206).
            if cand and not _os.path.isdir(cand):
                try:
                    from yunshu_engine.checkpoint_kind import hf_repo_to_path

                    cand = str(hf_repo_to_path(self.model_name))
                except Exception:
                    pass
            if cand and _os.path.isdir(cand):
                _refuse_unknown_modules(Path(cand))  # e.g. a Dense projection
            pcfg = _os.path.join(cand, "1_Pooling", "config.json")
            if cand and _os.path.isfile(pcfg):
                pooling = _pooling_from_spec(pcfg)
        except (_PoolingSpecError, ModelLoadError):
            raise
        except Exception:
            pooling = "MEAN"  # the spec could not be located (offline repo id): sentence-transformers default
        self._embed_pooling = pooling
        return pooling

    def embed(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        """Generate embeddings for the given texts.

        Uses the model's transformer backbone (before LM head) to extract hidden states,
        applies the model's intended pooling (MEAN/CLS/LAST — see
        _resolve_embedding_pooling), and optionally L2-normalizes the result (default:
        True, matching the OpenAI embeddings API contract).

        Runs synchronously — callers in async contexts should wrap with
        ``await loop.run_in_executor(get_mlx_executor(), engine.embed, texts)``.
        """
        if not self._loaded or self._model is None or self._tokenizer is None:
            raise RuntimeError("Engine not loaded — call start() first")

        import mlx.core as mx

        # Resolve the transformer backbone (before LM head projection).
        backbone = self._get_backbone()
        _pooling = self._resolve_embedding_pooling()

        embeddings: list[list[float]] = []
        for text in texts:
            tokens = self._tokenizer.encode(text)
            if not tokens:
                hidden_size = self._get_hidden_size()
                embeddings.append([0.0] * hidden_size)
                continue

            input_ids = mx.array([tokens])

            if backbone is not None:
                hidden = backbone(input_ids)
            else:
                output = self._model(input_ids)
                hidden = self._extract_hidden_states(output)

            # Pool over the sequence per the model's intended convention.
            if _pooling == "CLS":
                pooled = hidden[:, 0, :].squeeze(0)
            elif _pooling == "LAST":
                pooled = hidden[:, -1, :].squeeze(0)
            else:
                pooled = mx.mean(hidden, axis=1).squeeze(0)

            # bf16 hidden states: pool and normalise in float32, or the vector's norm is off
            # by ~1e-2 and cosines carry bf16 rounding.
            pooled = pooled.astype(mx.float32)
            if normalize:
                norm = mx.sqrt(mx.sum(pooled * pooled) + 1e-12)
                pooled = pooled / norm

            embeddings.append(pooled.tolist())

        # Row 270: the batch's intermediates would otherwise stay in the MLX buffer cache.
        from .mlx_executor import sync_and_clear_cache

        sync_and_clear_cache()
        return embeddings

    def pool(self, texts: list[str], pooling_type: str = "MEAN") -> list[list[float]]:
        """Extract pooled hidden states for the given texts.

        Args:
            texts: List of input strings.
            pooling_type: One of "MEAN", "CLS", "LAST".

        Returns:
            List of pooled hidden-state vectors (NOT normalized).
        """
        if not self._loaded or self._model is None or self._tokenizer is None:
            raise RuntimeError("Engine not loaded — call start() first")

        import mlx.core as mx

        # Pool over the transformer's HIDDEN states (before the LM head), matching
        # embed() and the OpenAI/vLLM pooling contract. Using self._model() here
        # would pool the vocab-space LOGITS instead — a different (huge) dim that
        # can't be compared with embed()'s output. See _get_backbone().
        backbone = self._get_backbone()

        results: list[list[float]] = []
        for text in texts:
            tokens = self._tokenizer.encode(text)
            if not tokens:
                hidden_size = self._get_hidden_size()
                results.append([0.0] * hidden_size)
                continue

            input_ids = mx.array([tokens])
            if backbone is not None:
                hidden = backbone(input_ids)
            else:
                output = self._model(input_ids)
                hidden = self._extract_hidden_states(output)

            if pooling_type.upper() == "CLS":
                pooled = hidden[0, 0, :]  # batch=0, first token
            elif pooling_type.upper() == "LAST":
                pooled = hidden[0, -1, :]  # batch=0, last token
            else:  # MEAN
                pooled = mx.mean(hidden, axis=1).squeeze(
                    0
                )  # [1, seq, d] -> [1, d] -> [d]

            results.append(pooled.tolist())

        return results

    def _extract_hidden_states(self, output) -> Any:
        """Extract hidden states from various model output formats.

        MLX models return either:
        - A plain mx.array (the logits or hidden states)
        - A tuple/list where the first element is hidden states
        - An object with .last_hidden_state attribute
        """
        import mlx.core as mx

        if isinstance(output, mx.array):
            hidden = output  # [batch, seq_len, hidden_size] — OR vocab-space logits
        elif isinstance(output, (tuple, list)):
            hidden = output[0]
        elif hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        else:
            # Fallback: try subscript access, otherwise return as-is
            try:
                hidden = output[0]
            except (TypeError, IndexError):
                return output
        # This is only reached when _get_backbone() returned None, so we ran
        # the FULL model and `hidden` may be vocab-space LOGITS, not hidden states.
        # Pooling those gives a wrong-dimensioned, meaningless embedding. Warn loudly
        # (once) when the last dim doesn't match the model's hidden_size — the router
        # fallback already has this awareness; the engine path was silent.
        _vocab = None
        for _obj in (
            getattr(self._model, "config", None),
            getattr(self._model, "args", None),
        ):
            _vocab = _vocab or getattr(_obj, "vocab_size", None)
        if _vocab and getattr(hidden, "ndim", 0) >= 1 and hidden.shape[-1] == _vocab:
            # Definitely vocabulary logits: an embedding of vocab size is wrong.
            raise RuntimeError(
                f"embed/pool: no transformer backbone resolved for {getattr(self, 'model_name', '?')}; "
                f"the model output has the vocabulary dimension ({_vocab}), not hidden "
                "states. This model cannot serve embeddings/pooling."
            )
        try:
            _hs = self._get_hidden_size()
            if (
                getattr(hidden, "ndim", 0) >= 1
                and _hs
                and hidden.shape[-1] != _hs
                and not getattr(self, "_warned_logits_pool", False)
            ):
                logger.warning(
                    "embed/pool: no transformer backbone resolved for %s — pooling raw "
                    "model output of dim %d (expected hidden_size %d). This is likely "
                    "vocab-space LOGITS → embeddings will be wrong-dimensioned and "
                    "semantically meaningless. Use a model with a recognizable backbone.",
                    self.model_name,
                    hidden.shape[-1],
                    _hs,
                )
                self._warned_logits_pool = True
        except Exception:
            pass
        return hidden

    def hidden_size(self) -> int:
        """The model's embedding width (raises when the checkpoint declares none)."""
        return self._get_hidden_size()

    def _get_hidden_size(self) -> int:
        """Get the model's hidden dimension size."""
        if hasattr(self._model, "config"):
            cfg = self._model.config
            for attr in ("hidden_size", "d_model", "n_embd", "embed_dim"):
                val = getattr(cfg, attr, None)
                if val is not None:
                    return cast(int, val)
        # Check args (MLX models store config in .args)
        args = getattr(self._model, "args", None)
        if args is not None:
            # Text config may be nested
            text_config = getattr(args, "text_config", None)
            for obj in (text_config, args):
                if obj is not None:
                    for attr in ("hidden_size", "d_model", "n_embd", "embed_dim"):
                        val = getattr(obj, attr, None)
                        if val is not None:
                            return cast(int, val)
        # Heuristic: check model layers
        if hasattr(self._model, "layers") and len(self._model.layers) > 0:
            layer = self._model.layers[0]
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "fc1"):
                return cast(int, layer.mlp.fc1.weight.shape[1])
        # no guess: an empty input's zero vector of a made-up size would be a silently wrong-dimension embedding
        raise RuntimeError(
            f"cannot determine the hidden size of {getattr(self, 'model_name', '?')} (no config.hidden_size / d_model / n_embd / embed_dim)"
        )

    def _get_backbone(self):
        """Resolve the transformer backbone (before LM head projection).

        MLX models have varying structures:
        - Qwen3.5: model.language_model.model (inner Qwen3_5TextModel)
        - Standard HF: model.model
        - Some use model.transformer

        The backbone returns hidden states of shape [batch, seq, hidden_size]
        without projecting through the vocabulary head.
        """
        m = self._model
        # Qwen3.5 and similar: model.language_model.model
        lm = getattr(m, "language_model", None)
        if lm is not None:
            inner = getattr(lm, "model", None)
            if inner is not None and callable(inner):
                return inner
        # Standard: model.model
        inner = getattr(m, "model", None)
        if inner is not None and callable(inner):
            return inner
        # Some architectures: model.transformer
        inner = getattr(m, "transformer", None)
        if inner is not None and callable(inner):
            return inner
        return None
