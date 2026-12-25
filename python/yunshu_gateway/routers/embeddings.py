from __future__ import annotations

"""OpenAI Embeddings API compatible router.

Supports text embedding generation for semantic search, clustering, etc.
Uses MLX-native model inference (BGE, E5, Nomic, etc.).
With YUNSHU_AUX_PLACEMENT=embedding=ane, BERT / XLM-R encoders (and Qwen3-Embedding once validated) run on
the Apple Neural Engine through the native runtime (no Core ML), keeping the GPU free for the main LLM.

All embeddings are L2-normalized to unit vectors by default, matching the
OpenAI API contract. Matryoshka dimension truncation is supported via the
``dimensions`` parameter.
"""

import logging
import math
from typing import TYPE_CHECKING, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, model_validator

from yunshu_engine import settings

from ..auth_guard import check_permission as _check_permission
from ..embedding_backend import engine_run_on_mlx
from ..large_body import LargeBodyRoute
from ..streaming import abandon_on_disconnect
from ._limits import require_text
from .models import check_model_access

if TYPE_CHECKING:
    from ..registry import EngineRegistry
from ._api_common import load_media_engine

logger = logging.getLogger(__name__)

router = APIRouter(tags=["embeddings"], route_class=LargeBodyRoute)

_VALID_ENCODING_FORMATS = {"float", "base64"}
_MAX_INPUT_TEXT_LENGTH = (
    65536  # chars per text input (8K-token models: ~8 chars/token at most)
)
_MAX_TOTAL_INPUTS = 2048


class EmbeddingRequest(BaseModel):
    model: str
    # OpenAI /v1/embeddings spec accepts:
    # - str (single text)
    # - list[str] (batch of texts)
    # - list[int] (single text as token IDs)
    # - list[list[int]] (batch of texts as token IDs)
    # We accept all four; token IDs are decoded to text via the model's
    # tokenizer before embedding so the existing embedding path can reuse
    # its tokenize+pool pipeline.
    # Plus a multimodal form for VL embedders (Qwen3-VL-Embedding): each item is
    # a {"text"?: str, "image"?: url|path|data-uri, "instruction"?: str} object,
    # embedded into the SAME space as text (cross-modal retrieval).
    # With ``messages`` (below) ``input`` may be omitted.
    input: str | list[str] | list[int] | list[list[int]] | list[dict] | None = None
    encoding_format: str = "float"  # float, base64
    # Matryoshka truncation. ASSUMES the model is MRL-trained — for a non-MRL embedder
    # this returns a degraded (but unit-norm) prefix; over-requesting native dim → 400.
    dimensions: int | None = None
    # OpenAI tracking field — accepted and ignored (no per-user behavior here).
    user: str | None = None
    # explicit pooling override (MEAN / CLS / LAST). When unset, the
    # engine auto-detects from the model's 1_Pooling/config.json.
    pooling_type: str | None = None
    # Optional retrieval instruction applied to items without their own
    # (multimodal/VL embedders only; ignored by plain text embedders).
    instruction: str | None = None
    # Task prompt name for models that define prompts (EmbeddingGemma 2: SearchQuery, Document,
    # QuestionAnswering, FactChecking, CodeRetrieval, Classification, Clustering,
    # SentenceSimilarity). Unset = the raw text. A per-item "task" overrides it.
    task: str | None = None
    # vLLM-style chat form: ONE embedding of a message list whose content parts may be text,
    # image_url, input_audio / audio_url and (frames) video. Multimodal embedders only.
    messages: list[dict] | None = None

    @model_validator(mode="after")
    def validate_request(self):
        require_text("model", self.model)
        if self.messages is not None:
            if self.input is not None:
                raise ValueError("pass either input or messages, not both")
            if not self.messages:
                raise ValueError("messages: cannot be an empty list")
            self.input = [messages_to_item(self.messages)]
        if self.input is None:
            raise ValueError(
                "input: field is required (or messages for multimodal models)"
            )
        if self.encoding_format not in _VALID_ENCODING_FORMATS:
            raise ValueError(
                f"encoding_format: must be one of {', '.join(sorted(_VALID_ENCODING_FORMATS))}, "
                f"got '{self.encoding_format}'"
            )
        # Validate input: string must be non-empty, list must have elements
        if isinstance(self.input, str) and not self.input.strip():
            raise ValueError("input: cannot be empty or whitespace-only")
        if isinstance(self.input, str) and len(self.input) > _MAX_INPUT_TEXT_LENGTH:
            raise ValueError(
                f"input: text length ({len(self.input)}) exceeds maximum ({_MAX_INPUT_TEXT_LENGTH})"
            )
        if isinstance(self.input, list) and not self.input:
            raise ValueError("input: cannot be an empty list")
        if isinstance(self.input, list) and len(self.input) > _MAX_TOTAL_INPUTS:
            raise ValueError(
                f"input: too many inputs ({len(self.input)} > {_MAX_TOTAL_INPUTS})"
            )
        # reject mixed-type lists. The handler discriminates on
        # input[0] only, so [1, "abc"] would silently mis-route to token-decode
        # and fail confusingly. Require homogeneous element types.
        if isinstance(self.input, list) and self.input:
            _first = type(self.input[0])
            if not all(isinstance(x, _first) for x in self.input):
                raise ValueError(
                    "input: list must be homogeneous (all strings, all token-ids, "
                    "or all token-id lists) — mixed types not allowed"
                )
            # enforce the per-input length cap on list[str] elements too. The cap
            # was only checked for a single-str input, so a list of N (up to 2048) arbitrarily
            # long strings bypassed it — an uncapped forward-pass / memory-pressure DoS seam on
            # a 36GB Mac. (Token-id-list inputs are bounded by the model context downstream.)
            if _first is str:
                for _i, _s in enumerate(self.input):
                    if len(_s) > _MAX_INPUT_TEXT_LENGTH:
                        raise ValueError(
                            f"input[{_i}]: text length ({len(_s)}) exceeds maximum "
                            f"({_MAX_INPUT_TEXT_LENGTH})"
                        )
        # Validate dimensions
        if self.dimensions is not None:
            if self.dimensions <= 0:
                raise ValueError("dimensions must be a positive integer")
            if self.dimensions > 8192:
                raise ValueError("dimensions must not exceed 8192")
        # validate the pooling override.
        if self.pooling_type is not None:
            _pt = self.pooling_type.upper()
            if _pt not in ("MEAN", "CLS", "LAST"):
                raise ValueError("pooling_type must be one of MEAN, CLS, LAST")
            self.pooling_type = _pt
        return self


def messages_to_item(messages: list[dict]) -> dict:
    """vLLM-style chat ``messages`` -> one multimodal item {"text": ... with <|image|> markers, ...}.

    Content parts keep their order: text parts are concatenated, an image_url / input_audio /
    audio_url / video part adds the model's placeholder and its media. A video part is
    {"type": "video", "frames": [<image url>, ...]} (the caller samples frames).
    """
    markers = {"image": "<|image|>", "audio": "<|audio|>", "video": "<|video|>"}
    text = ""
    media: dict[str, list] = {}

    def add(kind: str, value):
        nonlocal text
        text += markers[kind]
        media.setdefault(kind, []).append(value)

    for mi, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str):
            text += content
            continue
        if not isinstance(content, list):
            raise ValueError(
                f"messages[{mi}].content must be a string or a list of parts"
            )
        for part in content:
            t = part.get("type") if isinstance(part, dict) else None
            if t == "text":
                text += part.get("text", "")
            elif t == "image_url":
                u = part.get("image_url")
                add("image", u.get("url") if isinstance(u, dict) else u)
            elif t == "input_audio":
                d = part.get("input_audio") or {}
                data = d.get("data")
                if not data:
                    raise ValueError("input_audio needs base64 data")
                add("audio", "data:audio/wav;base64," + data)
            elif t == "audio_url":
                u = part.get("audio_url")
                add("audio", u.get("url") if isinstance(u, dict) else u)
            elif t == "video":
                if not part.get("frames"):
                    raise ValueError("video part needs a non-empty frames list")
                add("video", list(part["frames"]))
            else:
                raise ValueError(f"unsupported content part type {t!r}")
    item: dict = {"text": text}
    item.update(media)
    return item


@router.post("/embeddings", response_model=None)
@abandon_on_disconnect
async def create_embedding(req: EmbeddingRequest, request: Request):
    """Generate embeddings for the given input text(s)."""
    registry = request.app.state.registry
    _check_permission(request, "can_infer")
    check_model_access(request, req.model)
    from ..modality_metrics import note

    note(model=req.model)
    result = await embed_and_format(registry, req)
    note(
        items=len(result.get("data") or []),
        tokens=(result.get("usage") or {}).get("prompt_tokens"),
    )
    return JSONResponse(result)


async def embed_and_format(registry: EngineRegistry, req: EmbeddingRequest) -> dict:
    """Validate → resolve engine → embed → format an OpenAI embeddings dict.

    Auth-free core shared by the /v1/embeddings endpoint (which authorizes
    first) and the /v1/batch executor (authorized at submission time, like the
    other batch executors which call the engine directly). This is what
    un-stubbed batch embeddings — _execute_embedding used to raise
    "not yet supported".
    """
    # Handler-level validation (safety net beyond Pydantic model_validator)
    if req.input is None:
        raise HTTPException(status_code=422, detail="input is required")
    if req.encoding_format not in _VALID_ENCODING_FORMATS:
        raise HTTPException(
            status_code=422,
            detail=f"encoding_format must be one of {', '.join(sorted(_VALID_ENCODING_FORMATS))}, got '{req.encoding_format}'",
        )
    if isinstance(req.input, str) and not req.input.strip():
        raise HTTPException(
            status_code=422, detail="input cannot be empty or whitespace-only"
        )
    if isinstance(req.input, list):
        if not req.input:
            raise HTTPException(status_code=422, detail="input cannot be an empty list")
        if len(req.input) > _MAX_TOTAL_INPUTS:
            raise HTTPException(
                status_code=422,
                detail=f"input: too many inputs ({len(req.input)} > {_MAX_TOTAL_INPUTS})",
            )

    # Multimodal (Qwen3-VL) embedding path: a dedicated VL embedder takes
    # text / image / cross-modal items and pools them into one shared space.
    # Resolve the engine first; if it's a VL embedder, take the multimodal route
    # (the text path below re-resolves from the manager's cache — cheap).
    from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

    _vl = await _resolve_embedding_engine(registry, req.model)
    if isinstance(_vl, VLEmbeddingEngine):
        return await _embed_multimodal(req, _vl)
    if req.messages is not None or any(
        isinstance(x, dict) for x in _as_list(req.input)
    ):
        raise HTTPException(
            status_code=400,
            detail="image / audio / video inputs (messages or object items) need a multimodal "
            "embedding model such as EmbeddingGemma 2 or Qwen3-VL-Embedding",
        )

    # Normalize input to a list[str] by decoding any token-id forms first.
    # OpenAI spec: list[int] = single text as tokens, list[list[int]] = batch.
    texts: list[str] = []
    if isinstance(req.input, str):
        texts = [req.input]
    elif isinstance(req.input, list) and req.input and isinstance(req.input[0], int):
        # Single sequence of token ids — validate the WHOLE list is ints (not
        # just the first element) so mixed-type inputs like [1, "abc"] are
        # rejected explicitly instead of crashing in tokenizer.decode().
        for i, tok_id in enumerate(req.input):
            if not isinstance(tok_id, int) or isinstance(tok_id, bool):
                raise HTTPException(
                    status_code=422,
                    detail=f"input at index {i} is not an integer token id",
                )
        # distinguish "model not found" (404, matching the string-input path at
        # L203) from "model found but has no tokenizer" (400). The old `... if req.model
        # else None` collapsed a missing/unknown model into a misleading 400.
        _eng = await _resolve_embedding_engine(registry, req.model)
        if _eng is None:
            raise HTTPException(
                status_code=404, detail=f"Embedding model '{req.model}' not found"
            )
        _tok = getattr(_eng, "_tokenizer", None)
        if _tok is None:
            raise HTTPException(
                status_code=400,
                detail="Cannot decode token-id input: model tokenizer unavailable",
            )
        try:
            texts = [_tok.decode(req.input)]
        except Exception as e:
            raise HTTPException(
                status_code=400, detail=f"Failed to decode token-id input: {e}"
            ) from None
    elif isinstance(req.input, list) and req.input and isinstance(req.input[0], list):
        # Batch of token-id sequences — validate each sublist contains ints.
        for i, sub in enumerate(req.input):
            if not isinstance(sub, list):
                raise HTTPException(
                    status_code=422,
                    detail=f"input at index {i} must be a list of token ids",
                )
            for j, tok_id in enumerate(sub):
                if not isinstance(tok_id, int) or isinstance(tok_id, bool):
                    raise HTTPException(
                        status_code=422,
                        detail=f"input[{i}][{j}] is not an integer token id",
                    )
        _eng = await _resolve_embedding_engine(registry, req.model)
        if _eng is None:
            raise HTTPException(
                status_code=404, detail=f"Embedding model '{req.model}' not found"
            )
        _tok = getattr(_eng, "_tokenizer", None)
        if _tok is None:
            raise HTTPException(
                status_code=400,
                detail="Cannot decode token-id inputs: model tokenizer unavailable",
            )
        try:
            texts = [_tok.decode(ids) for ids in req.input]
        except Exception as e:
            raise HTTPException(
                status_code=400, detail=f"Failed to decode token-id inputs: {e}"
            ) from None
    else:
        # Already list[str]
        for i, t in enumerate(req.input):
            if not isinstance(t, str) or not t.strip():
                raise HTTPException(
                    status_code=422,
                    detail=f"input at index {i} is empty or whitespace-only",
                )
        texts = list(cast(list[str], req.input))

    if not texts:
        raise HTTPException(status_code=400, detail="Input cannot be empty")

    # Reject empty strings in the list
    for i, t in enumerate(texts):
        if not t.strip():
            raise HTTPException(
                status_code=400,
                detail=f"Input at index {i} is empty or whitespace-only",
            )

    if len(texts) > 2048:
        raise HTTPException(
            status_code=400,
            detail=f"Too many inputs: {len(texts)} > 2048",
        )

    # Resolve embedding engine
    engine = await _resolve_embedding_engine(registry, req.model)
    if engine is None:
        raise HTTPException(
            status_code=404,
            detail=f"Embedding model '{req.model}' not found",
        )

    # Retrieval instruction: E5 / BGE / Nomic-style text embedders expect a task
    # prefix inline (e.g. "query: …") to steer the vector. The multimodal path already
    # honors `instruction`; the text path silently dropped it. Prepend it so it counts.
    if req.instruction:
        texts = [f"{req.instruction}\n{t}" for t in texts]

    try:
        embeddings = await _generate_embeddings(
            engine,
            texts,
            model_id=req.model,
            pooling_type=req.pooling_type,
        )
    except MemoryError:
        logger.error("Embedding generation OOM", exc_info=True)
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except CannotEmbedError:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{req.model}' cannot produce embeddings; load an embedding model "
            "and name it in `model`",
        ) from None
    except Exception as e:
        logger.error(f"Embedding error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Embedding generation failed"
        ) from None

    # Resolve tokenizer for token counting (shared across iterations)
    tokenizer = getattr(engine, "_tokenizer", None) if engine else None

    # Format response
    data = []
    total_tokens = 0
    for i, (emb, text) in enumerate(zip(embeddings, texts, strict=False)):
        # Engine.embed() always returns a vector (zero vector for empty input),
        # so empty embeddings should not occur.  Warn and substitute a zero
        # vector to preserve the 1:1 index correspondence required by the
        # OpenAI API.  Skipping entries would create index gaps that break
        # client expectations.
        if not emb:
            logger.warning(
                "Empty embedding at index %d — engine returned no vector. "
                "Substituting zero vector to preserve index alignment.",
                i,
            )
            # Determine a reasonable dimension for the zero vector fallback.
            # Prefer another non-empty vector in this same batch (guarantees the
            # response's data[] are all equal-length, which the OpenAI contract and
            # downstream numpy/faiss loaders require). If the WHOLE batch is empty,
            # ask the engine for its real hidden_size rather than hardcoding 768 —
            # a 768 zero vector silently mismatches a 384/1024-dim model and poisons
            # the client's vector store.
            _native_dim = None
            for _e in embeddings:
                if _e:
                    _native_dim = len(_e)
                    break
            if _native_dim is None:
                try:
                    _native_dim = engine.hidden_size()
                except Exception:
                    _native_dim = None
            _dim = req.dimensions or _native_dim or 768
            emb = [0.0] * _dim

        # sanitize non-finite components (NaN/Inf) → 0.0 before serializing. A
        # NaN/Inf would (a) serialize as a bare NaN/Infinity literal in float mode (json
        # default allow_nan=True) → INVALID JSON per RFC 8259, which strict parsers (Go
        # encoding/json, simdjson) reject for the WHOLE response, and (b) pack garbage in
        # base64. This is the NaN-guard keystone (rerank/score/classify), un-propagated
        # to embeddings. embed() adds +1e-12 to the norm so it's rare, but the ANE /
        # fallback-logits paths can still yield a non-finite component.
        # sanitize BEFORE the Matryoshka truncation+renorm below, not after. With
        # the old order a single NaN component made norm = sqrt(...+NaN) = NaN, so `norm > 0`
        # was False and the renorm was SKIPPED — then the NaN was zeroed last, leaving a
        # NON-UNIT truncated vector (e.g. [3,4,NaN]→[3,4,0], L2=5). Cleaning first lets the
        # renorm see finite values and produce a true unit vector ([3,4,0]→[0.6,0.8,0]).
        if any(not math.isfinite(x) for x in emb):
            emb = [x if math.isfinite(x) else 0.0 for x in emb]

        # Truncate to requested dimensions (Matryoshka embedding support)
        if req.dimensions is not None and req.dimensions > 0:
            if len(emb) < req.dimensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"Requested dimensions {req.dimensions} exceeds model's "
                    f"native embedding dimension {len(emb)}",
                )
            emb = emb[: req.dimensions]
            # Re-normalize after truncation to maintain unit vector property
            norm = math.sqrt(sum(x * x for x in emb))
            if norm > 0:
                emb = [x / norm for x in emb]

        if req.encoding_format == "base64":
            import base64
            import struct

            packed = struct.pack(f"{len(emb)}f", *emb)
            emb_value: str | list[float] = base64.b64encode(packed).decode("ascii")
        else:
            emb_value = emb

        data.append(
            {
                "object": "embedding",
                "index": i,
                "embedding": emb_value,
            }
        )
        # Use tokenizer for accurate token count, fallback to word count.
        # Exclude special tokens (BOS/EOS) from the count to match OpenAI's
        # behavior where prompt_tokens only includes content tokens.
        if tokenizer:
            try:
                total_tokens += len(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                # Tokenizer doesn't support add_special_tokens — some MLX
                # tokenizers only accept a single positional argument.
                # The encode() result typically includes BOS (+1) and may
                # include EOS (+1), so we subtract up to 2 as a heuristic.
                # Guard against negative count for very short texts.
                raw_count = len(tokenizer.encode(text))
                total_tokens += max(1, raw_count - 2)
        else:
            total_tokens += max(1, len(text) // 4)

    _record_embedding_metrics(total_tokens)

    return {
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
    }


def _as_list(x) -> list:
    return x if isinstance(x, list) else [x]


def _finalize_embedding(emb: list[float], req: EmbeddingRequest):
    """Sanitize (NaN/Inf→0) → optional Matryoshka truncation+renorm → encode.

    Shared by the multimodal path; mirrors the text path's per-vector handling.
    """
    if any(not math.isfinite(x) for x in emb):
        emb = [x if math.isfinite(x) else 0.0 for x in emb]
    if req.dimensions is not None and req.dimensions > 0:
        if len(emb) < req.dimensions:
            raise HTTPException(
                status_code=400,
                detail=f"Requested dimensions {req.dimensions} exceeds model's "
                f"native embedding dimension {len(emb)}",
            )
        emb = emb[: req.dimensions]
        norm = math.sqrt(sum(x * x for x in emb))
        if norm > 0:
            emb = [x / norm for x in emb]
    if req.encoding_format == "base64":
        import base64
        import struct

        return base64.b64encode(struct.pack(f"{len(emb)}f", *emb)).decode("ascii")
    return emb


async def _embed_multimodal(req: EmbeddingRequest, engine) -> dict:
    """Embed text / image / cross-modal items via a VL embedder (Qwen3-VL).

    Each input item is a string (text) or a {"text"?, "image"?, "instruction"?}
    object. Images may be URLs, local paths, or data URIs. Returns the standard
    OpenAI embeddings response; prompt_tokens is reported as the item count
    (token counting is not meaningful for image inputs).
    """
    raw: list = req.input if isinstance(req.input, list) else [req.input]
    if raw and all(isinstance(x, int) and not isinstance(x, bool) for x in raw):
        raw = [raw]  # OpenAI: list[int] is ONE text as token ids
    items: list = []
    for i, it in enumerate(raw):
        if isinstance(it, list) and it and all(isinstance(x, int) for x in it):
            if not hasattr(engine, "decode"):
                raise HTTPException(
                    status_code=400,
                    detail="token-id input is not supported by this embedding model",
                )
            items.append(engine.decode(it))
        elif isinstance(it, str):
            if not it.strip():
                raise HTTPException(
                    status_code=422, detail=f"input at index {i} is empty"
                )
            items.append(it)
        elif isinstance(it, dict):
            if not any(it.get(k) for k in ("text", "image", "audio", "video")):
                raise HTTPException(
                    status_code=422,
                    detail=f"input at index {i} must have a 'text', 'image', 'audio' or 'video' key",
                )
            items.append(it)
        else:
            raise HTTPException(
                status_code=422,
                detail=f"input at index {i} must be a string or a {{text, image}} object",
            )
    tokens = None
    try:
        if hasattr(engine, "embed_with_usage"):
            vecs, tokens = await engine.embed_with_usage(
                items, instruction=req.instruction, task=req.task
            )
        else:
            vecs = await engine.embed(items, instruction=req.instruction)
    except HTTPException:
        raise
    except ValueError as e:
        if hasattr(
            engine, "embed_with_usage"
        ):  # bad task / media / markers: the caller's input
            raise HTTPException(status_code=400, detail=str(e)) from None
        raise
    except MemoryError:
        logger.error("VL embedding OOM", exc_info=True)
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except Exception as e:
        logger.error(f"VL multimodal embedding error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Embedding generation failed"
        ) from None

    data = [
        {"object": "embedding", "index": i, "embedding": _finalize_embedding(v, req)}
        for i, v in enumerate(vecs)
    ]
    n = tokens if tokens is not None else len(items)
    _record_embedding_metrics(n)
    return {
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {"prompt_tokens": n, "total_tokens": n},
    }


def _record_embedding_metrics(prompt_tokens: int) -> None:
    """Record embedding request metrics."""
    from ..x_yunshu import account_tokens

    account_tokens(prompt_tokens)  # the key's tokens_per_day counts embeddings too
    try:
        from ..middleware.metrics import get_metrics

        get_metrics().record_tokens(prompt_tokens, 0)
        get_metrics().record_inference()
    except Exception:
        pass


class CannotEmbedError(RuntimeError):
    """The served model has neither an embedder nor hidden states to pool."""


async def _resolve_embedding_engine(registry: EngineRegistry, model_id: str):
    """Find an embedding engine for the given model."""

    # Try model manager first
    manager = registry.model_manager
    if manager is not None:
        # Direct lookup
        entry = manager.get_entry(model_id)
        if entry is not None and entry.is_loaded and entry.engine is not None:
            return entry.engine

        # Try loading
        # a registered model that fails to load raises: another model's vectors would be silently wrong
        engine = await load_media_engine(manager, model_id)
        if engine is not None:
            return engine

    # Single engine
    engine = registry.get_engine()
    if engine and engine.is_loaded:
        return engine

    return None


async def _native_embeddings(engine, texts: list[str]) -> list[list[float]] | None:
    """Embeddings from the native ANE programs on the dedicated worker, or None when the placement is not ``ane`` or the checkpoint
    has no native program (the typed reason is logged once and the GPU path serves it)."""
    import asyncio

    from yunshu_engine import aux_executor
    from yunshu_engine.ane import native_embed

    try:
        want = aux_executor.parse_placement(settings.get("YUNSHU_AUX_PLACEMENT")).get(
            "embedding", "gpu"
        )
    except aux_executor.PlacementSyntaxError:
        return None
    if want != "ane":
        return None
    path = getattr(engine, "_model_path", None)
    why = native_embed.refusal(str(path) if path else None)
    if why:
        aux_executor.log_placement(
            aux_executor.Placement("embedding", "gpu", "ane", why)
        )
        return None
    loop = asyncio.get_running_loop()
    worker = aux_executor.worker_executor("ane")
    svc = await loop.run_in_executor(worker, native_embed.service_for, str(path))
    out: list[list[float]] = []
    for i in range(0, len(texts), 32):  # a client disconnect cancels between slices
        out += await loop.run_in_executor(worker, svc.embed, texts[i : i + 32])
    return out


def _workspace(engine, texts: list[str]) -> int:
    """What the engine says a slice of ``texts`` needs beyond its weights, for the memory ledger (0: no estimate)."""
    estimate = getattr(engine, "workspace_bytes", None)
    return estimate("embed", {"texts": texts}) if callable(estimate) else 0


async def _release_batch(engine) -> None:
    release = getattr(engine, "release_batch", None)
    if callable(release):
        await engine_run_on_mlx(engine, release)


async def _generate_embeddings(
    engine, texts: list[str], model_id: str = "", pooling_type: str | None = None
) -> list[list[float]]:
    """Generate embeddings using the engine.

    Supports:
    1. native ANE path: YUNSHU_AUX_PLACEMENT=embedding=ane and a checkpoint the native programs can run
    2. Engine with embed() method (native embedding model, already normalized)
    3. Fallback: use hidden states from the model with L2 normalization

    ``pooling_type`` (MEAN/CLS/LAST) overrides the model's auto-detected
    pooling via the engine's pool() — for callers who know their model's correct
    pooling or want a specific one.
    """
    # ── Explicit pooling override → engine.pool() (skips ANE/embed auto-detect) ──
    if pooling_type and hasattr(engine, "pool"):
        # one engine task per slice, as embed(): a large batch must not hold the main model until it is done
        from yunshu_engine.engine_work import run_sliced

        try:
            vecs = await run_sliced(
                engine,
                lambda part: engine.pool(part, pooling_type),
                texts,
                workspace=_workspace(engine, texts),
            )
        finally:
            await _release_batch(engine)
        # pool() returns UN-normalized vectors, but embed() (the
        # auto-detect path) returns L2-normalized ones and the OpenAI/vLLM
        # contract is unit vectors. L2-normalize here so the override doesn't
        # silently yield non-unit embeddings (wrong cosine similarities).
        import math

        out = []
        for v in vecs:
            norm = math.sqrt(sum(x * x for x in v))
            out.append([x / norm for x in v] if norm > 0 else v)
        return out
    # ── native ANE placement (YUNSHU_AUX_PLACEMENT=embedding=ane): BERT / XLM-R encoders, Qwen3-Embedding when validated ──
    native = await _native_embeddings(engine, texts)
    if native is not None:
        return native

    # ── Engine with embed() method (TextEmbedder.embed normalizes by default) ──
    if hasattr(engine, "embed"):
        # embed() is synchronous and does GPU work: run on the MLX thread
        from yunshu_engine.engine_work import run_sliced

        try:
            out = await run_sliced(
                engine, engine.embed, texts, workspace=_workspace(engine, texts)
            )
        finally:
            await _release_batch(engine)
        return cast(list[list[float]], out)

    # Fallback: pooled hidden states of the served language model (no dedicated embedder).
    tokenizer = getattr(engine, "_tokenizer", None)
    model = getattr(engine, "_model", None)
    if tokenizer is None or model is None:
        raise CannotEmbedError("Engine does not support embedding generation")

    from yunshu_engine.hidden_pooling import pooled_embeddings

    return cast(
        list[list[float]],
        await engine_run_on_mlx(
            engine, lambda: pooled_embeddings(model, tokenizer, texts, "MEAN")
        ),
    )
