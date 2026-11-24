from __future__ import annotations

"""Scoring endpoints: /v1/pooling, /v1/score, /v1/rerank, /v1/classify.

Cross-encoders jointly score query/document pairs; embedding models retain cosine
scoring and zero-shot label similarity. Sequence classifiers use their trained heads.
"""
import logging
import math
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from ..auth_guard import check_permission as _check_permission
from .models import _check_model_access

logger = logging.getLogger(__name__)

router = APIRouter(tags=["scoring"])

_VALID_POOLING_TYPES = {"CLS", "MEAN", "LAST"}
_VALID_SCORING_TYPES = {"cosine", "dot", "euclidean"}
_MAX_DOCUMENT_LENGTH = 8192  # max characters per document for rerank
# /v1/embeddings caps every input string (8192 chars) and the list (2048
# elements); the scoring endpoints only capped rerank *documents*, leaving the rerank
# query, score text_1/text_2, pooling input and classify input/labels uncapped per-text —
# a single ~10MB string (under the global 10MB body limit) or a 2048-list of multi-KB
# strings drives one giant uncapped forward pass (context-length / memory-pressure DoS on
# a 36GB Mac). Apply the same caps as embeddings at the schema boundary.
_MAX_INPUT_TEXT_LENGTH = 8192  # chars per scoring text input
_MAX_INPUT_TEXTS = 2048  # elements per scoring list input


def _reject_overlong_texts(field: str, texts: list[str]) -> None:
    """Raise (→ 422) if any text exceeds the per-text char cap. Count caps are enforced
    by each validator (some lists, like score's, broadcast)."""
    for i, t in enumerate(texts):
        if isinstance(t, str) and len(t) > _MAX_INPUT_TEXT_LENGTH:
            raise ValueError(
                f"{field}: item at index {i} exceeds {_MAX_INPUT_TEXT_LENGTH} characters "
                f"({len(t)}). Split or truncate the input."
            )


# ── Request models ───────────────────────────────────────────────────────────


class PoolingRequest(BaseModel):
    model: str
    input: str | list[str]
    pooling_type: str = "CLS"  # CLS, MEAN, LAST
    encoding_format: str = "float"

    @model_validator(mode="after")
    def validate_request(self):
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        if self.pooling_type.upper() not in _VALID_POOLING_TYPES:
            raise ValueError(
                f"pooling_type: must be one of {', '.join(sorted(_VALID_POOLING_TYPES))}, got '{self.pooling_type}'"
            )
        if self.encoding_format not in ("float", "base64"):
            raise ValueError(
                f"encoding_format: must be 'float' or 'base64', got '{self.encoding_format}'"
            )
        # Validate input: string must be non-empty, list must have elements
        if isinstance(self.input, str) and not self.input.strip():
            raise ValueError("input: cannot be empty or whitespace-only")
        if isinstance(self.input, list) and not self.input:
            raise ValueError("input: cannot be an empty list")
        if isinstance(self.input, list):
            if len(self.input) > _MAX_INPUT_TEXTS:
                raise ValueError(f"input: maximum {_MAX_INPUT_TEXTS} items per request")
            for i, t in enumerate(self.input):
                if not isinstance(t, str) or not t.strip():
                    raise ValueError(
                        f"input: item at index {i} is empty or whitespace-only"
                    )
        _reject_overlong_texts(
            "input", self.input if isinstance(self.input, list) else [self.input]
        )
        return self


class ScoreRequest(BaseModel):
    model: str
    text_1: str | list[str]
    text_2: str | list[str]
    scoring_type: str = "cosine"  # cosine, dot, euclidean
    use_activation: bool | None = None
    instruction: str | None = Field(default=None, max_length=_MAX_INPUT_TEXT_LENGTH)
    chat_template_kwargs: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_score_aliases(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            for field, aliases in (
                ("text_1", ("queries", "data_1")),
                ("text_2", ("documents", "items", "data_2")),
            ):
                if field not in data:
                    for alias in aliases:
                        if alias in data:
                            data[field] = data[alias]
                            break
        return data

    @property
    def effective_instruction(self):
        """The single instruction source: chat_template_kwargs.instruction wins."""
        kwargs = self.chat_template_kwargs or {}
        unsupported = set(kwargs) - {"instruction"}
        if unsupported:
            raise HTTPException(
                400,
                "Unsupported score chat_template_kwargs: "
                + ", ".join(sorted(unsupported)),
            )
        instruction = kwargs.get("instruction", self.instruction)
        if instruction is not None and (
            not isinstance(instruction, str)
            or len(instruction) > _MAX_INPUT_TEXT_LENGTH
        ):
            raise HTTPException(
                400,
                f"instruction must be a string of at most {_MAX_INPUT_TEXT_LENGTH} characters",
            )
        return instruction

    @model_validator(mode="after")
    def validate_request(self):
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        if self.scoring_type not in _VALID_SCORING_TYPES:
            raise ValueError(
                f"scoring_type: must be one of {', '.join(sorted(_VALID_SCORING_TYPES))}, got '{self.scoring_type}'"
            )
        texts_a = self.text_1 if isinstance(self.text_1, list) else [self.text_1]
        texts_b = self.text_2 if isinstance(self.text_2, list) else [self.text_2]
        if not texts_a or all(not t.strip() for t in texts_a):
            raise ValueError("text_1: field is required and cannot be empty")
        if not texts_b or all(not t.strip() for t in texts_b):
            raise ValueError("text_2: field is required and cannot be empty")
        # Reject individual empty items
        for i, t in enumerate(texts_a):
            if not isinstance(t, str) or not t.strip():
                raise ValueError(
                    f"text_1: item at index {i} is empty or whitespace-only"
                )
        for i, t in enumerate(texts_b):
            if not isinstance(t, str) or not t.strip():
                raise ValueError(
                    f"text_2: item at index {i} is empty or whitespace-only"
                )
        # when both inputs are LISTS of length > 1,
        # they must match. List-of-1 broadcasts to any length (existing
        # behavior tested in test_score_request_broadcast). Equal-length is
        # always OK. Mismatched non-broadcastable rejected to prevent the
        # silent zip-shortest behavior that returned fewer scores than caller
        # expected.
        if isinstance(self.text_1, list) and isinstance(self.text_2, list):
            la, lb = len(texts_a), len(texts_b)
            if la != lb and la != 1 and lb != 1:
                raise ValueError(
                    f"text_1 / text_2 length mismatch: {la} vs {lb}. "
                    f"Lengths must match or one side must be length=1 for broadcast."
                )
        if len(texts_a) > _MAX_INPUT_TEXTS:
            raise ValueError(f"text_1: maximum {_MAX_INPUT_TEXTS} items per request")
        if len(texts_b) > _MAX_INPUT_TEXTS:
            raise ValueError(f"text_2: maximum {_MAX_INPUT_TEXTS} items per request")
        _reject_overlong_texts("text_1", texts_a)
        _reject_overlong_texts("text_2", texts_b)
        return self


def _validate_rerank_item(field: str, i: int, item) -> None:
    """A rerank query/document is a non-empty string OR a {text?, image?} object.

    The object form (multimodal) is only meaningful for a cross-encoder reranker
    (Qwen3-VL-Reranker); the bi-encoder cosine fallback rejects it at serve time.
    """
    if isinstance(item, str):
        if not item.strip():
            raise ValueError(f"{field}: item at index {i} is empty or whitespace-only")
        _reject_overlong_texts(field, [item])
    elif isinstance(item, dict):
        if not (item.get("text") or item.get("image")):
            raise ValueError(
                f"{field}: object at index {i} must have a 'text' or 'image' key"
            )
        if item.get("text"):
            _reject_overlong_texts(field, [item["text"]])
    else:
        raise ValueError(
            f"{field}: item at index {i} must be a string or a {{text, image}} object"
        )


class RerankRequest(BaseModel):
    model: str
    # str (text) or a {text?, image?} object (multimodal, cross-encoder only).
    query: str | dict
    documents: list[str | dict]
    top_n: int | None = None
    return_documents: bool = True
    # Optional retrieval instruction — used by a true cross-encoder reranker
    # (Qwen3-VL-Reranker); ignored by the bi-encoder cosine fallback.
    instruction: str | None = Field(default=None, max_length=_MAX_INPUT_TEXT_LENGTH)
    use_activation: bool | None = None

    @model_validator(mode="after")
    def validate_request(self):
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        _validate_rerank_item("query", 0, self.query)
        if not self.documents:
            raise ValueError("documents: field is required and cannot be empty")
        if self.top_n is not None:
            if self.top_n <= 0:
                raise ValueError("top_n: must be a positive integer")
            if self.top_n > 2048:
                raise ValueError("top_n: maximum 2048")
        for i, doc in enumerate(self.documents):
            _validate_rerank_item("documents", i, doc)
        if len(self.documents) > 2048:
            raise ValueError("documents: maximum 2048 documents per request")
        return self

    @property
    def is_multimodal(self) -> bool:
        return isinstance(self.query, dict) or any(
            isinstance(d, dict) for d in self.documents
        )


class ClassifyRequest(BaseModel):
    model: str
    input: str | list[str]
    labels: list[str] = Field(default_factory=list)
    # Softmax temperature over label cosine similarities (lower = sharper). This is
    # embedding-similarity zero-shot classification, not a trained classifier head.
    temperature: float = Field(default=0.07, gt=0.0, le=10.0)

    @model_validator(mode="before")
    @classmethod
    def _accept_candidate_labels_alias(cls, data):
        """Accept HuggingFace zero-shot 'candidate_labels' as an alias for 'labels'.

        If both are provided, 'labels' wins (explicit canonical name).
        """
        if isinstance(data, dict):
            if not data.get("labels") and data.get("candidate_labels"):
                data = dict(data)
                data["labels"] = data["candidate_labels"]
        return data

    @model_validator(mode="after")
    def validate_request(self):
        if not self.model or not self.model.strip():
            raise ValueError("model: field is required and cannot be empty")
        inputs = self.input if isinstance(self.input, list) else [self.input]
        if not inputs or any(not t.strip() for t in inputs):
            raise ValueError("input: field is required and cannot be empty")
        if len(inputs) > _MAX_INPUT_TEXTS:
            raise ValueError(f"input: maximum {_MAX_INPUT_TEXTS} items per request")
        if self.labels and len(self.labels) < 2:
            raise ValueError("labels: at least 2 labels required for classification")
        if len(self.labels) > _MAX_INPUT_TEXTS:
            raise ValueError(f"labels: maximum {_MAX_INPUT_TEXTS} labels per request")
        # Validate individual labels are not empty
        for i, label in enumerate(self.labels):
            if not isinstance(label, str) or not label.strip():
                raise ValueError(
                    f"labels: item at index {i} is empty or whitespace-only"
                )
        _reject_overlong_texts("input", inputs)
        _reject_overlong_texts("labels", self.labels)
        return self


# ── /v1/pooling ──────────────────────────────────────────────────────────────


@router.post("/pooling", response_model=None)
async def create_pooling(req: PoolingRequest, request: Request):
    _check_permission(request, "can_infer")
    _check_model_access(request, req.model)
    texts = req.input if isinstance(req.input, list) else [req.input]

    engine = await _resolve_engine(req.model)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not found")

    try:
        raw = await _get_hidden_states(engine, texts, req.pooling_type.upper())
    except MemoryError:
        logger.error("Pooling OOM", exc_info=True)
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        # bad-input errors should be 400 not 500
        logger.warning(f"Pooling validation: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"Pooling error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Pooling failed") from None

    data = []
    total_tokens = 0
    tok = getattr(engine, "_tokenizer", None)
    for i, vec in enumerate(raw):
        # preserve 1:1 input↔output index alignment. The old code SKIPPED
        # empty vectors and re-indexed the survivors with a contiguous counter, so a
        # single empty result silently shifted every later entry's index and returned
        # fewer rows than inputs — the caller could no longer map results back to
        # inputs. Mirror /v1/embeddings: substitute a zero vector and keep index `i`.
        # (Rarely hit — pool() returns a zero vector, not [] — but the contract
        # requires alignment.)
        if not vec:
            logger.warning(
                "Empty pooled vector at input index %d — engine returned no vector. "
                "Substituting zero vector to preserve index alignment.",
                i,
            )
            _native_dim = None
            for _v in raw:
                if _v:
                    _native_dim = len(_v)
                    break
            vec = [0.0] * (_native_dim or 768)
        # pool() returns RAW, un-normalized hidden states (no +1e-12 norm
        # protection like embed()), so a degenerate/overflowing state can yield NaN/Inf
        # components. The other three scoring endpoints sanitize their scalar
        # scores, but /v1/pooling shipped its vectors un-checked — and JSONResponse renders
        # with allow_nan=False, so a single non-finite component raised an uncaught
        # ValueError at the return (a 500), and in base64 mode struct.pack packed garbage.
        # Mirror /v1/embeddings: coerce non-finite components to 0.0.
        if any(not math.isfinite(x) for x in vec):
            vec = [x if math.isfinite(x) else 0.0 for x in vec]
        val: str | list[float]
        if req.encoding_format == "base64":
            import base64
            import struct

            packed = struct.pack(f"{len(vec)}f", *vec)
            val = base64.b64encode(packed).decode("ascii")
        else:
            val = vec
        data.append({"object": "pooling", "index": i, "data": val})
        total_tokens += len(tok.encode(texts[i])) if tok else max(1, len(texts[i]) // 4)

    return JSONResponse(
        {
            "object": "list",
            "data": data,
            "model": req.model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }
    )


# ── /v1/score ────────────────────────────────────────────────────────────────


@router.post("/score", response_model=None)
async def create_score(req: ScoreRequest, request: Request):
    _check_permission(request, "can_infer")
    _check_model_access(request, req.model)
    texts_a = req.text_1 if isinstance(req.text_1, list) else [req.text_1]
    texts_b = req.text_2 if isinstance(req.text_2, list) else [req.text_2]

    # Broadcast single-element lists
    if len(texts_a) != len(texts_b):
        if len(texts_a) == 1:
            texts_a = texts_a * len(texts_b)
        elif len(texts_b) == 1:
            texts_b = texts_b * len(texts_a)
        else:
            raise HTTPException(
                status_code=400,
                detail="text_1 and text_2 must have same length or be broadcastable (length 1)",
            )

    engine = await _resolve_engine(req.model)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not found")

    from yunshu_engine.scoring_engine import TextScoringEngine

    instruction = req.effective_instruction
    if isinstance(engine, TextScoringEngine):
        if req.scoring_type != "cosine":
            raise HTTPException(
                400, "scoring_type is only configurable for embedding models"
            )
        try:
            scores = await engine.score_pairs(
                list(zip(texts_a, texts_b, strict=True)),
                instruction=instruction,
                use_activation=req.use_activation is not False,
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        except MemoryError:
            raise HTTPException(507, "Out of GPU memory") from None
        return JSONResponse(
            {
                "object": "list",
                "id": f"score-{uuid.uuid4().hex}",
                "created": int(time.time()),
                "model": req.model,
                "data": [
                    {"object": "score", "index": i, "score": score}
                    for i, score in enumerate(scores)
                ],
                "usage": engine.token_usage(
                    pairs=list(zip(texts_a, texts_b, strict=True)),
                    instruction=instruction,
                ),
            }
        )

    # Remaining engines: use_activation is a TextScoringEngine-only knob. Like vLLM, a
    # bi-encoder ignores `instruction`; a VL cross-encoder reranker (is_reranker) uses it.
    is_cross = getattr(engine, "is_reranker", False) is True
    if req.use_activation is not None:
        raise HTTPException(400, "use_activation requires a text cross-encoder")

    # dot/euclidean need RAW (un-normalized) vectors; cosine needs unit vectors.
    _norm_for_score = req.scoring_type == "cosine"
    cross_scores = None
    try:
        if is_cross:
            if req.scoring_type != "cosine":
                raise HTTPException(
                    400, "Cross-encoder score does not support dot/euclidean"
                )
            cross_scores = []
            for query, document in zip(texts_a, texts_b, strict=True):
                scores = await engine.rerank(query, [document], instruction=instruction)
                if len(scores) != 1:
                    raise ValueError("Cross-encoder must return one score per pair")
                cross_scores.append(float(scores[0]))
            emb_a, emb_b = [], []
        else:
            # Like vLLM, bi-encoder scoring does not apply a score template or instruction.
            emb_a = await _get_embeddings(engine, texts_a, normalize=_norm_for_score)
            emb_b = await _get_embeddings(engine, texts_b, normalize=_norm_for_score)
    except HTTPException:
        raise
    except MemoryError:
        logger.error("Score OOM", exc_info=True)
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        logger.warning(f"Score validation: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"Score error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Scoring failed") from None

    data = []
    total_tokens = 0
    tok = getattr(engine, "_tokenizer", None)
    try:
        for i in range(len(texts_a)):
            score = (
                cross_scores[i]
                if cross_scores is not None
                else _compute_similarity(emb_a[i], emb_b[i], req.scoring_type)
            )
            if not math.isfinite(score):
                score = 0.0
            data.append({"object": "score", "index": i, "score": score})
            total_tokens += (
                len(tok.encode(texts_a[i])) if tok else max(1, len(texts_a[i]) // 4)
            )
            total_tokens += (
                len(tok.encode(texts_b[i])) if tok else max(1, len(texts_b[i]) // 4)
            )
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e)) from None

    return JSONResponse(
        {
            "object": "list",
            "id": f"score-{uuid.uuid4().hex}",
            "created": int(time.time()),
            "data": data,
            "model": req.model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }
    )


# ── /v1/rerank ───────────────────────────────────────────────────────────────


async def _rerank_cross_encoder(
    req: RerankRequest, engine, truncated_docs: list[str]
) -> JSONResponse:
    """Rerank via a true cross-encoder (Qwen3-VL-Reranker).

    Scores each (query, document) pair jointly rather than comparing separate
    embeddings — higher accuracy than the bi-encoder cosine fallback. Returns the
    same response shape as the cosine path so clients see no difference.
    """
    from yunshu_engine.scoring_engine import TextScoringEngine

    kwargs: dict[str, Any] = {"instruction": req.instruction}
    if isinstance(engine, TextScoringEngine):
        kwargs["use_activation"] = req.use_activation is not False
    elif req.use_activation is not None:
        raise HTTPException(
            400, "use_activation is currently supported for text cross-encoders"
        )
    try:
        scores = await engine.rerank(req.query, truncated_docs, **kwargs)
    except MemoryError:
        logger.error("Cross-encoder rerank OOM", exc_info=True)
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:
        logger.error(f"Cross-encoder rerank error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Reranking failed") from None

    scored: list[tuple[int, float]] = []
    for i, s in enumerate(scores):
        s = float(s)
        if not math.isfinite(s):  # guard NaN/Inf so it can't corrupt the sort
            s = 0.0
        scored.append((i, s))
    scored.sort(key=lambda x: x[1], reverse=True)
    if req.top_n is not None and req.top_n > 0:
        scored = scored[: req.top_n]

    results: list[dict[str, Any]] = []
    for idx, score in scored:
        item: dict[str, Any] = {"index": idx, "relevance_score": round(score, 6)}
        if req.return_documents:
            doc = req.documents[idx]
            # echo the original doc: a {text/image} object passes through, a bare
            # string is wrapped as {"text": ...} (Cohere-compatible shape)
            item["document"] = doc if isinstance(doc, dict) else {"text": doc}
        results.append(item)

    from yunshu_engine.scoring_engine import TextScoringEngine

    n = len(truncated_docs) + 1
    usage = (
        engine.token_usage(
            pairs=[(req.query, d) for d in truncated_docs], instruction=req.instruction
        )
        if isinstance(engine, TextScoringEngine)
        else {"prompt_tokens": n, "total_tokens": n}
    )
    return JSONResponse(
        {
            "id": f"rerank-{int(time.time())}",
            "object": "list",
            "model": req.model,
            "results": results,
            "usage": usage,
        }
    )


@router.post("/rerank", response_model=None)
async def create_rerank(req: RerankRequest, request: Request):
    _check_permission(request, "can_infer")
    _check_model_access(request, req.model)
    # Truncate long text documents; {text/image} objects pass through untouched.
    truncated_docs = []
    for doc in req.documents:
        if isinstance(doc, str) and len(doc) > _MAX_DOCUMENT_LENGTH:
            logger.debug(
                "Truncating document from %d to %d chars",
                len(doc),
                _MAX_DOCUMENT_LENGTH,
            )
            truncated_docs.append(doc[:_MAX_DOCUMENT_LENGTH])
        else:
            truncated_docs.append(doc)

    engine = await _resolve_engine(req.model)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not found")

    # True cross-encoder rerank: a dedicated Qwen3-VL-Reranker scores each
    # (query, document) PAIR jointly (yes/no token-logit gap), which is more
    # accurate than embedding the query and documents separately and taking
    # cosine. Use it when such a model is loaded; otherwise fall through to the
    # bi-encoder cosine path below.
    # Only a true CROSS-ENCODER (Qwen3-VL-Reranker) scores (query, doc) jointly via
    # the yes/no logit gap. A VL *embedding* model reuses the same class but was never
    # trained on the reranker prompt format — running it through the cross path yields
    # plausible-but-meaningless scores. Gate on is_reranker; a multimodal request still
    # needs a real reranker (the bi-encoder cosine path can't ingest images).
    from yunshu_engine.scoring_engine import TextScoringEngine
    from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

    if isinstance(engine, (VLEmbeddingEngine, TextScoringEngine)) and getattr(
        engine, "is_reranker", False
    ):
        return await _rerank_cross_encoder(req, engine, truncated_docs)

    if req.use_activation is not None:
        raise HTTPException(400, "use_activation requires a text cross-encoder")

    # Multimodal (image) query/documents only make sense for a cross-encoder
    # reranker — the bi-encoder cosine fallback embeds text and can't ingest images.
    if req.is_multimodal:
        raise HTTPException(
            status_code=400,
            detail=(
                "multimodal rerank (image query/documents) requires a cross-encoder "
                "reranker model such as Qwen3-VL-Reranker; the loaded model "
                f"'{req.model}' only supports text bi-encoder rerank"
            ),
        )

    try:
        # Compute normalized embeddings for query and documents
        query_emb = (await _get_embeddings(engine, [req.query]))[0]
        doc_embs = await _get_embeddings(engine, truncated_docs)
    except MemoryError:
        logger.error("Rerank OOM", exc_info=True)
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        logger.warning(f"Rerank validation: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"Rerank error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Reranking failed") from None

    # Score each document against the query using cosine similarity
    # Since embeddings are L2-normalized, cosine similarity = dot product
    scored = []
    try:
        if not query_emb:
            # If query embedding is empty, all documents get relevance 0.0
            scored = [(i, 0.0) for i in range(len(doc_embs))]
        else:
            for i, doc_emb in enumerate(doc_embs):
                if not doc_emb:
                    scored.append((i, 0.0))
                    continue
                cos_sim = _compute_similarity(query_emb, doc_emb, "cosine")
                # Scale cosine [-1, 1] to relevance [0, 1]
                relevance = (cos_sim + 1.0) / 2.0
                # a NaN/Inf component in an embedding (overflow/degenerate
                # pooled state — the cosine norm==0 guard doesn't catch Inf) makes
                # relevance non-finite, which (a) CORRUPTS the sort below — every
                # comparison against NaN is False so Timsort can't place it, leaving a
                # position-dependent broken order, and the top_n slice then drops
                # genuinely high-scoring docs — and (b) serializes as a bare `NaN` JSON
                # literal (invalid per RFC 8259). Coerce to 0.0 (least-relevant, sorts
                # last) so a bad embedding can't mis-rank the whole result set.
                if not math.isfinite(relevance):
                    relevance = 0.0
                scored.append((i, relevance))
    except ValueError as e:
        logger.error(f"Rerank scoring error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from None

    # Sort by relevance descending
    scored.sort(key=lambda x: x[1], reverse=True)

    # Apply top_n
    if req.top_n is not None and req.top_n > 0:
        scored = scored[: req.top_n]

    tok = getattr(engine, "_tokenizer", None)
    total_tokens = len(tok.encode(req.query)) if tok else max(1, len(req.query) // 4)
    for doc in truncated_docs:
        total_tokens += len(tok.encode(doc)) if tok else max(1, len(doc) // 4)

    results: list[dict[str, Any]] = []
    for _rank, (idx, score) in enumerate(scored):
        item: dict[str, Any] = {
            "index": idx,
            "relevance_score": round(score, 6),
        }
        if req.return_documents:
            item["document"] = {"text": req.documents[idx]}
        results.append(item)

    return JSONResponse(
        {
            "id": f"rerank-{int(time.time())}",
            "object": "list",
            "model": req.model,
            "results": results,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }
    )


# ── /v1/classify ─────────────────────────────────────────────────────────────


@router.post("/classify", response_model=None)
async def classify_input(req: ClassifyRequest, request: Request):
    _check_permission(request, "can_infer")
    _check_model_access(request, req.model)
    """Classify input text using a model's hidden states.

    Returns class probabilities computed from the model's pooled
    hidden representation using a softmax over label embeddings.
    Uses temperature scaling (temperature=0.07) on cosine similarities
    to produce well-separated probability distributions.
    """
    engine = await _resolve_engine(req.model)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not found")

    from yunshu_engine.scoring_engine import TextScoringEngine

    if isinstance(engine, TextScoringEngine):
        if req.labels:
            raise HTTPException(
                400, "Head classifiers use checkpoint labels; omit labels"
            )
        texts = req.input if isinstance(req.input, list) else [req.input]
        try:
            probs = await engine.classify(texts)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        except MemoryError:
            raise HTTPException(507, "Out of GPU memory") from None
        data = [
            {"object": "classification", "index": i, "probs": row}
            for i, row in enumerate(probs)
        ]
        result = {
            "object": "list",
            "model": req.model,
            "data": data,
            "labels": engine.labels,
            "usage": engine.token_usage(texts=texts),
        }
        if isinstance(req.input, str):
            result["results"] = sorted(
                [
                    {"label": label, "score": prob, "index": i}
                    for i, (label, prob) in enumerate(
                        zip(engine.labels, probs[0], strict=True)
                    )
                ],
                key=lambda x: x["score"],
                reverse=True,
            )
        return JSONResponse(result)
    if not req.labels or isinstance(req.input, list):
        raise HTTPException(
            400,
            "Zero-shot classification requires one input string and at least two labels",
        )

    try:
        input_emb = (await _get_embeddings(engine, [req.input]))[0]
        label_embs = await _get_embeddings(engine, req.labels)
    except MemoryError:
        logger.error("Classify OOM", exc_info=True)
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        # e.g. a chat model that cannot be a text embedder: the caller's model choice, a 400
        logger.warning(f"Classify validation: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"Classify error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Classification failed") from None

    # Compute cosine similarity between input and each label embedding.
    # Temperature scaling sharpens the distribution so the top label gets a
    # meaningful probability rather than a near-uniform spread (request-tunable).
    temperature = req.temperature
    scores = []
    try:
        for label_emb in label_embs:
            sim = _compute_similarity(input_emb, label_emb, "cosine")
            _logit = sim / temperature
            # a non-finite sim would make the softmax below all-NaN, corrupting
            # the ENTIRE classification distribution (exp(NaN)=NaN). Coerce to a very
            # negative logit (≈ prob 0 for that label) so one bad label can't poison all.
            if not math.isfinite(_logit):
                _logit = -1e30
            scores.append(_logit)
    except ValueError as e:
        logger.error(f"Classify scoring error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from None

    # Stable softmax
    max_score = max(scores) if scores else 0
    exp_scores = [math.exp(s - max_score) for s in scores]
    total = sum(exp_scores)
    if total == 0:
        # All exponentials underflowed to zero — fall back to uniform distribution
        n = len(exp_scores)
        probs = [1.0 / n] * n if n > 0 else []
    else:
        probs = [e / total for e in exp_scores]

    results: list[dict[str, Any]] = []
    for i, (label, prob) in enumerate(zip(req.labels, probs, strict=False)):
        results.append({"label": label, "score": round(prob, 6), "index": i})

    results.sort(key=lambda x: x["score"], reverse=True)

    tok = getattr(engine, "_tokenizer", None)
    total_tokens = len(tok.encode(req.input)) if tok else max(1, len(req.input) // 4)
    for label in req.labels:
        total_tokens += len(tok.encode(label)) if tok else max(1, len(label) // 4)

    return JSONResponse(
        {
            "model": req.model,
            "results": results,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }
    )


# ── Shared helpers ───────────────────────────────────────────────────────────


async def _resolve_engine(model_id: str):
    from ..engine import get_engine, get_model_manager

    manager = get_model_manager()
    if manager is not None:
        entry = manager.get_entry(model_id)
        if entry is not None and entry.is_loaded and entry.engine is not None:
            return entry.engine
        try:
            return await manager.get_engine(model_id)
        except KeyError:
            # Not registered — fall through to the single-engine path below
            # (single-engine/stub mode). Mirrors embeddings._resolve_embedding_engine.
            pass
        except Exception:
            # The model IS registered but failed to load. Do NOT fall through to
            # the default engine — serving pooling/score/rerank/classify from a
            # DIFFERENT model than the caller asked for is silently incorrect
            # (the wrong-model-serving class hardened in embeddings.py).
            logger.warning(
                "Failed to load engine for scoring model %r", model_id, exc_info=True
            )
            return None

    engine = get_engine()
    if engine and engine.is_loaded:
        return engine
    return None


async def _get_embeddings(
    engine, texts: list[str], normalize: bool = True
) -> list[list[float]]:
    """Get embeddings for scoring tasks.

    ``normalize=True`` (default) L2-normalizes — correct for cosine similarity.
    ``normalize=False`` returns raw pooled vectors — REQUIRED for ``dot`` and
    ``euclidean`` scoring: on unit vectors a dot product collapses to cosine and
    euclidean distance becomes a monotone re-encoding of cosine, so both would
    silently return cosine-equivalent scores instead of the requested metric.

    Uses engine.embed() when available; falls back to raw hidden-state extraction
    + mean pooling.
    """
    from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

    if isinstance(engine, VLEmbeddingEngine):
        # Multimodal VL embedder: embed() is async and takes no `normalize` kwarg
        # (it runs on its own executor). The generic run_in_executor(partial(...))
        # path would hand back an un-awaited coroutine / TypeError → 500.
        vecs: list[list[float]] = await engine.embed(list(texts))
        if normalize:
            vecs = [_l2_normalize(v) for v in vecs]
        return vecs

    if hasattr(engine, "embed"):
        import asyncio
        import functools

        from yunshu_engine.mlx_executor import get_mlx_executor

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            get_mlx_executor(),
            functools.partial(engine.embed, texts, normalize=normalize),
        )

    return await _fallback_embeddings(engine, texts, "MEAN", normalize=normalize)


def _l2_normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


async def _get_hidden_states(
    engine, texts: list[str], pooling_type: str
) -> list[list[float]]:
    """Get pooled hidden states (NOT normalized) for the pooling endpoint.

    Uses engine.pool() when available for proper pooling support.
    Falls back to engine.embed() only when no pooling-specific method exists.
    """
    from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

    if isinstance(engine, VLEmbeddingEngine):
        # VL embedder has no pool() and no _tokenizer (only _processor), so the
        # _fallback_embeddings path below would crash. Pooling-type semantics don't
        # map onto the VL embedder's fixed pooled vector — reject clearly.
        raise HTTPException(
            status_code=400,
            detail="/v1/pooling is not supported for multimodal VL embedding "
            "models; use /v1/embeddings for pooled vectors.",
        )

    if hasattr(engine, "pool"):
        import asyncio

        from yunshu_engine.mlx_executor import get_mlx_executor

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            get_mlx_executor(), engine.pool, texts, pooling_type
        )

    # Fallback: raw hidden state extraction with pooling
    return await _fallback_embeddings(engine, texts, pooling_type, normalize=False)


async def _fallback_embeddings(
    engine,
    texts: list[str],
    pooling_type: str,
    normalize: bool = False,
) -> list[list[float]]:
    """Fallback embedding extraction using raw model forward pass.

    Args:
        engine: Engine with _tokenizer and _model attributes.
        texts: Input strings.
        pooling_type: "CLS", "MEAN", or "LAST".
        normalize: If True, L2-normalize the output vectors.
    """
    import asyncio

    import mlx.core as mx

    from yunshu_engine.mlx_executor import get_mlx_executor

    tokenizer = getattr(engine, "_tokenizer", None)
    model = getattr(engine, "_model", None)
    if tokenizer is None or model is None:
        raise ValueError(
            "This model cannot produce embeddings; load an embedding model for /v1/score, /v1/rerank, /v1/pooling and /v1/classify"
        )

    loop = asyncio.get_running_loop()

    def _compute_all():
        results = []
        for text in texts:
            tokens = tokenizer.encode(text)
            if not tokens:
                results.append([])
                continue

            input_ids = mx.array([tokens])

            # resolve the TRUE hidden-state backbone (mirrors the engine's
            # _get_backbone). For mlx-vlm models, model.language_model is a LanguageModel
            # that applies lm_head → returns vocab-space LOGITS, not hidden states; its
            # inner `.model` is the real text backbone. The old resolution returned the
            # wrapper (or even `model.model`) and pooled LOGITS silently → wrong-dimensioned,
            # semantically meaningless embeddings (the logits→backbone bug, never
            # propagated into this scoring fallback sibling). Descend to language_model.model
            # first, then the standard model.model / body / transformer / backbone.
            backbone = None
            _lm = getattr(model, "language_model", None)
            if _lm is not None:
                _inner = getattr(_lm, "model", None)
                if _inner is not None and callable(_inner):
                    backbone = _inner
            if backbone is None:
                for _attr in ("model", "body", "transformer", "backbone"):
                    _cand = getattr(model, _attr, None)
                    if _cand is not None and callable(_cand):
                        backbone = _cand
                        break
            try:
                out = backbone(input_ids) if backbone is not None else model(input_ids)
            except TypeError:
                out = model(input_ids)

            # Extract hidden states (handles mx.array, tuple, LanguageModelOutput,
            # and — last resort — CausalLM logits).
            if isinstance(out, mx.array):
                hidden = out
            elif isinstance(out, (tuple, list)):
                hidden = out[0]
            elif hasattr(out, "last_hidden_state"):
                hidden = out.last_hidden_state
            elif hasattr(out, "hidden_states") and out.hidden_states:
                hidden = out.hidden_states[-1]
            elif hasattr(out, "logits"):
                # the backbone resolution above should prevent reaching here.
                # Pooling vocab-space logits yields a meaningless embedding — warn loudly
                # (was SILENT) so a mis-resolved model surfaces instead of returning a
                # confidently-wrong vector.
                logger.warning(
                    "embedding fallback got logits (no hidden-state backbone for %s) — "
                    "pooled vector is approximate/meaningless",
                    type(model).__name__,
                )
                hidden = out.logits
            else:
                hidden = out

            # Pooling
            if pooling_type == "CLS":
                pooled = hidden[:, 0, :]
            elif pooling_type == "LAST":
                pooled = hidden[:, -1, :]
            else:  # MEAN
                pooled = mx.mean(hidden, axis=1)

            if normalize:
                # L2 normalize
                pooled_flat = pooled.reshape(-1)
                norm = mx.sqrt(mx.sum(pooled_flat * pooled_flat) + 1e-12)
                pooled = pooled / norm

            pooled_list = pooled.tolist()
            results.append(
                pooled_list[0]
                if isinstance(pooled_list, list) and len(pooled_list) == 1
                else pooled_list
            )
        return results

    try:
        return await loop.run_in_executor(get_mlx_executor(), _compute_all)
    except (AttributeError, TypeError):
        # e.g. hybrid / linear-attention backbones that need a decode cache to run.
        raise ValueError(
            "This model architecture cannot be used as a text embedder; load a dedicated "
            "embedding model"
        ) from None


def _compute_similarity(a: list[float], b: list[float], method: str) -> float:
    """Compute similarity between two vectors.

    Raises ValueError if vectors have different dimensions — a dimension
    mismatch indicates a bug upstream (e.g. different models or broken
    truncation) and must not be silently ignored.
    """
    if not a or not b:
        return 0.0

    if len(a) != len(b):
        raise ValueError(
            f"Vector dimension mismatch: {len(a)} != {len(b)}. "
            "Both vectors must come from the same model."
        )

    if method == "cosine":
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    elif method == "dot":
        return sum(x * y for x, y in zip(a, b, strict=False))
    elif method == "euclidean":
        return -math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=False)))
    else:
        raise ValueError(f"Unknown scoring method: {method}")
