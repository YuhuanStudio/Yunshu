"""Text cross-encoders: Qwen3 yes/no and trained sequence-classification heads.

Loads published float and quantized safetensors, preserving trained heads. Unsupported architectures
fail explicitly instead of silently using an embedding or an untrained head.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

from . import remote_code
from .active_tracking import tracks_active
from .modality_engine import ModalityEngine

# Cross-encoder families (prompt recipe, answer tokens, length cap) are data: data/scoring_families.json.
_FAMILIES: dict = json.loads(
    (Path(__file__).parent / "data" / "scoring_families.json").read_text()
)


def scoring_family(kind: str) -> dict:
    return cast("dict", _FAMILIES[kind])


def sigmoid(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError("Non-finite classification logit")
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def probabilities(logits: list[float], multi_label: bool = False) -> list[float]:
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("Empty or non-finite classification logits")
    if len(logits) == 1 or multi_label:
        return [sigmoid(x) for x in logits]
    exps = [math.exp(x - max(logits)) for x in logits]
    return [x / sum(exps) for x in exps]


def qwen_input_ids(
    tokenizer, query: str, document: str, instruction=None, max_length=8192
):
    """Model-card recipe: truncate the body, always preserve system and answer suffix."""
    fam = scoring_family("qwen3")
    prefix = tokenizer.encode(fam["prefix"], add_special_tokens=False)
    suffix = tokenizer.encode(fam["suffix"], add_special_tokens=False)
    budget = max_length - len(prefix) - len(suffix)
    if budget <= 0:
        raise ValueError("Context too short for the reranker template")
    body = f"<Instruct>: {fam['default_instruction'] if instruction is None else instruction}\n<Query>: {query}\n<Document>: {document}"
    ids = tokenizer(body, truncation=True, max_length=budget)["input_ids"]
    return prefix + ids + suffix


def config_value(config: dict, key: str, *, class_lacks=None):
    """``config[key]``, else the HF config class default of its ``model_type`` (new ``save_pretrained`` omits
    default values, so a missing key is that default, not an unknown). ``class_lacks``: what a missing key means
    when the installed config class no longer has the field at all (the only option left). Refused when
    nothing names it."""
    if key in config:
        return config[key]
    family = config.get("model_type")
    try:
        from transformers import AutoConfig

        cls_config = AutoConfig.for_model(cast(str, family))
        if not hasattr(cls_config, key) and class_lacks is not None:
            return class_lacks
        default = getattr(cls_config, key)
    except (ImportError, ValueError, KeyError, AttributeError):
        raise ValueError(
            f"{family or 'model'} config lacks {key} and it has no known default: refusing to guess it"
        ) from None
    return default


def scoring_max_length(config: dict, tokenizer_max_length=None) -> int:
    limit = int(config["max_position_embeddings"])
    if config.get("model_type") == "qwen3":
        return cast(int, min(scoring_family("qwen3")["max_length"], limit))
    if config.get("model_type") in ("roberta", "xlm-roberta"):
        limit -= int(config_value(config, "pad_token_id")) + 1
    return (
        min(limit, int(tokenizer_max_length))
        if tokenizer_max_length is not None
        else limit
    )


def scoring_kind(config: dict, model_path: str) -> str | None:
    architectures = config.get("architectures") or []
    if any(a.endswith("ForSequenceClassification") for a in architectures):
        return "head"
    if (
        config.get("model_type") == "qwen3"
        and "reranker" in model_path.lower()
        and (not architectures or architectures == ["Qwen3ForCausalLM"])
    ):
        return "qwen3"
    return None


class _ClassifierLogits:
    """Adapt upstream's typed output while exposing its trained head/parameters."""

    def __init__(self, model):
        self.model = model

    def __call__(self, **inputs):
        return self.model(**inputs).logits

    def __getattr__(self, name):
        return getattr(self.model, name)


def load_sequence_classifier(path: str, config: dict):
    """Keep the trained head using mlx-vlm's maintained encoder/quantized loader."""
    family = config.get("model_type")
    if family not in ("bert", "roberta", "xlm-roberta"):
        raise ValueError(
            f"Sequence classification architecture '{family}' is not supported; supported: bert, roberta, xlm-roberta"
        )
    for key, supported in (
        ("hidden_act", "gelu"),
        ("position_embedding_type", "absolute"),
    ):
        value = config_value(config, key, class_lacks=supported)
        if value != supported:
            raise ValueError(
                f"Only GELU / absolute-position encoder classifiers are supported ({key}={value!r})"
            )
    from mlx_vlm.encoder_loader import load_encoder_model

    labels = int(config.get("num_labels", len(config.get("id2label", {})) or 2))
    model = load_encoder_model(
        Path(path),
        model_remapping={"roberta": "xlm_roberta", "xlm-roberta": "xlm_roberta"},
        model_class_name="SequenceClassificationModel",
        config=config,
        config_overrides={"num_labels": labels},
        strict=True,
    )
    return _ClassifierLogits(model)


class TextScoringEngine(ModalityEngine):
    modality = "rerank"

    def __init__(self, model_path: str, config: Any = None):
        self._config = json.loads((Path(model_path) / "config.json").read_text())
        self.kind = scoring_kind(self._config, model_path)
        # an XLM-R / BERT cross-encoder has a native ANE backend (YUNSHU_AUX_PLACEMENT=rerank=ane): see ane/small_models
        from .ane import small_models

        if small_models.available() and small_models.supports_scoring(
            self._config, self.kind
        ):
            self.supported_devices = ("gpu", "ane")
        super().__init__(model_path)
        self._ane: Any = None
        self.num_labels = int(
            self._config.get("num_labels", len(self._config.get("id2label", {})) or 2)
        )
        self.is_reranker = self.kind == "qwen3" or self.num_labels == 1
        self.is_classifier = self.kind == "head"
        self.supports_multimodal = False
        self._model = self._tokenizer = None

    @property
    def is_loaded(self):
        if self.placement.device == "ane":
            return self._ane is not None
        return self._model is not None

    def _load_sync(self):
        from transformers import AutoTokenizer

        if self.placement.device == "ane":
            # no MLX here: the native ANE programs of this checkpoint are compiled on the dedicated ANE worker
            from .ane.small_models import load_scoring

            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_path, trust_remote_code=remote_code.trusted()
            )
            self._ane = load_scoring(self._model_path, self._config, self.kind)
            return
        if self.kind == "qwen3":
            from mlx_vlm.utils import get_model_path, load_model

            model = load_model(get_model_path(self._model_path)).language_model
        elif self.kind == "head":
            model = load_sequence_classifier(self._model_path, self._config)
        else:
            raise ValueError("Not a supported scoring checkpoint")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_path, trust_remote_code=remote_code.trusted()
        )
        self._model = model

    def _release(self):
        ane, self._ane = self._ane, None
        if ane is not None:
            ane.close()
        self._model = self._tokenizer = None

    def _encode_head(self, first, second=None):
        limit = scoring_max_length(self._config, self._tokenizer.model_max_length)
        return self._tokenizer(first, second, truncation=True, max_length=limit)

    def token_usage(self, texts=None, pairs=None, instruction=None):
        if self._tokenizer is None:
            return {"prompt_tokens": 0, "total_tokens": 0}
        if pairs is not None:
            if self.kind == "qwen3":
                n = sum(
                    len(
                        qwen_input_ids(
                            self._tokenizer,
                            a,
                            b,
                            instruction,
                            scoring_max_length(self._config),
                        )
                    )
                    for a, b in pairs
                )
            else:
                n = sum(len(self._encode_head(a, b)["input_ids"]) for a, b in pairs)
        else:
            n = sum(len(self._encode_head(t)["input_ids"]) for t in texts)
        return {"prompt_tokens": n, "total_tokens": n}

    def _head_logits(self, first, second=None):
        import mlx.core as mx

        if not self.is_loaded:
            raise RuntimeError("Engine not started")
        encoded = self._encode_head(first, second)
        inputs = {
            k: mx.array([v])
            for k, v in encoded.items()
            if k in ("input_ids", "attention_mask", "token_type_ids")
        }
        logits = self._model(**inputs).astype(mx.float32)
        mx.eval(logits)
        return logits[0].tolist()

    def workspace_bytes(self, entry: str, params: dict) -> int:
        """Scoring runs one forward per pair: the working set is that of the longest query + document pair in words
        (Qwen3-Reranker measured); classification has no measurement here."""
        if entry != "score_pairs":
            return 0
        from .workspace_estimates import RERANK, step_up, words

        longest = max(
            (
                words(a) + words(b)
                for a, b in params.get("pairs") or ()
                if isinstance(a, str)
            ),
            default=0,
        )
        return step_up(RERANK, longest) if longest else 0

    @tracks_active
    async def score_pairs(
        self, pairs: list[tuple[str, str]], instruction=None, use_activation=True
    ):
        if not self.is_reranker:
            raise ValueError(
                "/v1/score requires a single-label cross-encoder or an embedding model"
            )
        if not all(isinstance(a, str) and isinstance(b, str) for a, b in pairs):
            raise ValueError("Text rerankers require string query/documents")

        if self.placement.device == "ane":
            return await self._score_pairs_ane(pairs, instruction, use_activation)

        def score(part):
            import mlx.core as mx

            if not self.is_loaded:
                raise RuntimeError("Engine not started")
            scores = []
            for a, b in part:
                if self.kind == "head":
                    value = self._head_logits(a, b)[0]
                    scores.append(sigmoid(value) if use_activation else value)
                else:
                    ids = qwen_input_ids(
                        self._tokenizer,
                        a,
                        b,
                        instruction,
                        scoring_max_length(self._config),
                    )
                    out = self._model(mx.array([ids]))
                    # mlx-vlm's language model returns an output object
                    logits = getattr(out, "logits", out)[0, -1].astype(mx.float32)
                    fam = scoring_family(self.kind)
                    yes = self._tokenizer.convert_tokens_to_ids(fam["positive_token"])
                    no = self._tokenizer.convert_tokens_to_ids(fam["negative_token"])
                    gap = logits[yes] - logits[no]
                    mx.eval(gap)
                    value = float(gap.item())
                    scores.append(sigmoid(value) if use_activation else value)
            if not all(math.isfinite(s) for s in scores):
                raise ValueError("Non-finite classification logit")
            return scores

        from .engine_work import run_sliced

        return await run_sliced(self, score, pairs)

    async def _score_pairs_ane(self, pairs, instruction, use_activation):
        """Native ANE scoring on the dedicated worker: a few pairs per task so a disconnect stops between tasks."""
        import asyncio

        if not self.is_loaded:
            raise RuntimeError("Engine not started")
        ane = self._ane
        loop = asyncio.get_running_loop()
        out: list[float] = []
        for i in range(0, len(pairs), 8):
            part = pairs[i : i + 8]
            logits = await loop.run_in_executor(
                self._executor, ane.score_pairs, part, instruction
            )
            out += [sigmoid(v) if use_activation else v for v in logits]
        if not all(math.isfinite(s) for s in out):
            raise ValueError("Non-finite classification logit")
        return out

    async def rerank(self, query, documents, instruction=None, use_activation=True):
        return await self.score_pairs(
            [(query, d) for d in documents], instruction, use_activation
        )

    def embed(self, texts, normalize=True, **kwargs):
        raise ValueError(
            "Scoring checkpoints do not provide embeddings; load an embedding model"
        )

    def pool(self, texts, pooling_type="CLS"):
        raise ValueError(
            "Scoring checkpoints do not provide pooled embeddings; use /v1/score or /v1/classify"
        )

    @tracks_active
    async def classify(self, texts: list[str]):
        if not self.is_classifier:
            raise ValueError("This reranker has no sequence classification head")
        if self.placement.device == "ane":
            raise ValueError(
                "classification runs on the GPU placement (rerank=ane scores query/document pairs only)"
            )
        return await self.run_on_mlx(
            lambda: [
                probabilities(
                    self._head_logits(t),
                    self._config.get("problem_type") == "multi_label_classification",
                )
                for t in texts
            ]
        )

    @property
    def labels(self):
        mapping = self._config.get("id2label", {})
        return [mapping.get(str(i), f"LABEL_{i}") for i in range(self.num_labels)]
