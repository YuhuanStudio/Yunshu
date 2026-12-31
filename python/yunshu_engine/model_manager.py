from __future__ import annotations

"""Yunshu Model Manager — Multi-model serving with LRU eviction.

Manages multiple loaded models with memory-aware lifecycle:
- Lazy loading on first request
- LRU eviction when memory pressure exceeds threshold
- Pinned models that are never evicted
- Memory settle barrier (verify MLX actually freed memory)
- Support for multiple engine types: LLM, VLM, TTS, ASR, ImageGen

Model type detection uses dynamic library probing instead of static lists:
- Tries mlx-lm first (import mlx_lm.models.{model_type})
- Falls back to config structure heuristics (vision_config, etc.)
- This gives 0-day support for any new model mlx-lm adds
"""


import asyncio
import collections
import contextlib
import functools
import gc
import importlib
import itertools
import json
import logging
import threading
import time
from collections.abc import Callable, Coroutine, Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import mlx.core as mx

from .arch.formats import engine_kind, senses
from .footprint_sampler import return_freed_heap
from .idle_memory import gpu_work
from .memory_admission import (
    COMPRESS_FREELY_BYTES,
    GIB,
    IDLE_WAIT_S,
    HostAdmission,
    MemoryAdmissionError,
    MemoryBusyError,
    process_footprint,
)
from .memory_ledger import SETTLE_S, Kind, Lease, get_ledger, plan_fit
from .request_tracker import current_request_info
from .serving.lease_scope import (
    LeaseScope as LeaseScope,
)
from .serving.lease_scope import (
    lease_scope as lease_scope,
)
from .serving.lease_scope import lease_scope_now
from .serving.work_scheduler import PRESENCE, background_now
from .types import EngineConfig

if TYPE_CHECKING:
    from .engine_protocols import ResidentModel


# how often a load that waits for room looks again (Ollama's convergence loop, server/sched.go)
ROOM_POLL_S = 0.25
# a request held for memory asks for idle models this often at most
SPARE_EVERY_S = 1.0
# a load that goes on waiting says so in the log this often
WAIT_LOG_S = 30.0
# Unload an idle model instead of letting macOS compress a part of it only when at least this share of it is missing.
# A choice, not a measurement. The two measured rates alone (43 GB came back in 16.6 s, 2.6 GB/s; Qwen4 loads its 36 GiB
# in 15 to 22 s, about 2 GB/s) say never: having all of it brought back is still quicker than loading it. What they leave
# out speaks for unloading: weights do not compress, so the part is written to the SSD first, while the load or the
# request that needs the room waits for it; it wears the SSD; and a model that is mostly out comes back page by page
# during the first tokens. The rate of that write was not measured: it takes real memory pressure on a Mac in use. At
# 3 GB/s both ways cost the same at 0.7. What counts as missing is an upper bound, one more reason not to go lower.
UNLOAD_SHARE = 0.7
TAKEN_SHOWN_S = 60.0  # how long after its next use the status says why a model was slow
LEAST_LOSS_MODELS = 10  # all sets of so many are tried
# What a model that writes text needs beside its weights for a first short request. Measured for the load's own test request:
# 0.59 GiB (Qwen3.5-0.8B), 1.17 (2B), about 1.3 (9B, from its workspace probe).
FIRST_REQUEST_BYTES = int(1.5 * GIB)
# The least of these: a person's load is not kept waiting for more before anybody knows what this model needs.
FIRST_REQUEST_LEAST = GIB // 2
# What may still be counted when an unload is over: other work of the process moves its footprint, too. The late part is a
# fixed amount (1.5 GiB, 12-24), whatever the size of the model, so this is no share of it.
STILL_COUNTED_BYTES = GIB // 4


logger = logging.getLogger(__name__)

#: Callables run (cheaply, possibly from the asyncio thread) when a model starts or finishes
#: loading or is unloaded: the console change feed samples the status again at once.
state_listeners: list[Callable[[], None]] = []


def notify_state_change() -> None:
    for fn in list(state_listeners):
        try:
            fn()
        except Exception:  # noqa: BLE001 - a listener must never break a load
            logger.debug("model state listener failed", exc_info=True)


class ModelType(Enum):
    LLM = auto()
    VLM = auto()
    TTS = auto()
    ASR = auto()
    IMAGE_GEN = auto()
    OCR = auto()
    STS = auto()
    VIDEO = auto()
    EMBEDDING = auto()  # dedicated multimodal embedder (Qwen3-VL-Embedding)
    CLASSIFIER = auto()  # trained sequence-classification head
    RERANKER = auto()  # cross-encoder reranker (Qwen3-VL-Reranker)
    DECISION = (
        auto()
    )  # backbone + trained decision head (Cloudflare Clef): /v1/decisions
    DRAFTER = auto()  # a speculative-decoding drafter (DFlash2): used by its target model, never served alone
    ENCODER = auto()  # an encoder that generates no text (masked LM, an RL agent's encoder): not servable here

    @property
    def needs_kv(self) -> bool:
        """True when the model decodes autoregressively and so keeps a KV cache next to its weights
        (the load-time memory check reserves ``kv_reserve_ratio`` of the weights for it). Forward-only
        models (TTS / ASR decoders keep their own small state, embedding / rerank / classifier /
        decision encoders) and denoisers (image, video) hold no persistent KV."""
        return self in _KV_MODEL_TYPES


_KV_MODEL_TYPES = frozenset(
    {ModelType.LLM, ModelType.VLM, ModelType.STS, ModelType.OCR}
)  # OCR is a VLM's autoregressive decode (OCREngine wraps an Engine)


# mlx-lm's MODEL_REMAPPING lives in arch/formats/engine_kind.py; kept here as the name yunshu_gateway imports.
_MODEL_TYPE_REMAP = engine_kind.MODEL_TYPE_REMAP


def canonical_model_type(kind: str) -> str:
    """``kind`` (a config ``model_type``, lowercased with ``_``) under the name mlx-lm loads it as."""
    return engine_kind.remap(kind)


def model_kind(model_type: ModelType, engine: Any = None) -> str:
    """A model's kind from its capabilities, never from a class name: "llm", "vlm", "omni", or the lower-cased
    ModelType name for the other modalities ("tts", "asr", "ocr", "image_gen", ...). "omni" means the model answers
    in speech (speech-to-speech or a Talker); a model that only takes audio in (Gemma 4 E2B/E4B) stays "vlm" or "llm"
    and its audio input is in the card's input_modalities. A loaded text engine's own flags win over the load-time
    classification (speech out -> omni, vision -> vlm)."""
    if model_type in (ModelType.LLM, ModelType.VLM, ModelType.STS):
        if (
            model_type is ModelType.STS
            or getattr(engine, "_has_speech_out", False) is True
        ):
            return "omni"
        if getattr(engine, "has_vision", False) is True:
            return "vlm"
        return "vlm" if model_type is ModelType.VLM and engine is None else "llm"
    return model_type.name.lower()


def _detect_model_type(model_path: str) -> ModelType:
    """Detect model type from config files.

    Dynamic detection strategy (0-day support):
    1. Image gen: model_index.json or diffusion directory structure
    2. Read config.json → model_type → try mlx-lm import
    3. If mlx-lm supports it, check for vision_config → VLM vs LLM
    4. If mlx-lm doesn't support it, check for ASR/TTS heuristics
    5. Default: LLM
    """
    p = Path(model_path)
    # Decision models: a trained head sits next to the backbone. Loaded as a plain LLM/VLM the
    # head would be dropped silently, so the head's files decide, before any other signal.
    from .decision_engine import is_decision_checkpoint
    from .model_discovery import folder_name

    if is_decision_checkpoint(p):
        return ModelType.DECISION

    # MiniMax-H3 bundle (DiT + text encoder + VAEs in one directory): text-to-video + audio
    from .h3.bundle import is_h3_bundle

    if is_h3_bundle(p):
        return ModelType.VIDEO

    from .arch.formats.picture_families import family_for_path

    declared_picture = family_for_path(p)
    if declared_picture is not None and declared_picture.driver == "native":
        return ModelType.IMAGE_GEN

    # Image gen: diffusion pipeline models have model_index.json
    if (p / "model_index.json").exists():
        return ModelType.IMAGE_GEN
    if all((p / d).is_dir() for d in ("vae", "text_encoder")) and any(
        (p / d).is_dir()
        for d in ("transformer", "unet")  # Stable Diffusion's is a U-Net
    ):
        return ModelType.IMAGE_GEN

    if (p / "rl_agent_config.json").exists():
        return (
            ModelType.ENCODER
        )  # an RL agent (Laya): its encoder generates no text, config.json or not
    config_path = p / "config.json"
    if senses.turn_detector({}, p):
        return (
            ModelType.ENCODER
        )  # used by the realtime session, never listed as a chat model
    if not config_path.exists():
        # No config: the directory name decides (ordered rules in engine_kind)
        kind = engine_kind.kind_from_name(
            folder_name(p).lower(), engine_kind.NAME_RULES_NO_CONFIG
        )
        return ModelType[kind] if kind else ModelType.LLM

    try:
        with open(config_path) as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError):
        return ModelType.LLM

    # a converted checkpoint may carry null for either (CSM)
    if senses.turn_detector(config):
        return ModelType.ENCODER
    model_type = str(config.get("model_type") or "").lower().replace("-", "_")
    architectures = config.get("architectures") or []
    name_lower = folder_name(p).lower()
    if any(str(a).endswith("DraftModel") for a in architectures):
        # DFlash2DraftModel and friends: offered as a chat model they failed to load (12-15 console model menu)
        return ModelType.DRAFTER
    if any(
        str(a).endswith(("ForMaskedLM", "ForPreTraining", "ForTokenClassification"))
        for a in architectures
    ):
        return ModelType.ENCODER
    if not model_type and "_diffusers_version" in config:
        # A diffusers component (a lone DiT / UNet / transformer config) is never a chat model. Classified as an LLM it
        # was offered in the console's chat model menu (12-15: a MiniMax-H3 DiT, "MiniMaxH3DiTModel", 36 GB).
        cls = str(config.get("_class_name", "")).lower()
        video = engine_kind.is_video_name(name_lower) or any(
            k in cls for k in ("video", "h3", "3d", "t2v", "wan")
        )
        return ModelType.VIDEO if video else ModelType.IMAGE_GEN
    if not model_type and {"encoder_rates", "decoder_rates", "codebook_size"} <= set(
        config
    ):
        # a neural audio codec (SNAC): sound in and out of another model, it writes no text
        return ModelType.ENCODER
    if not model_type and "istftnet" in config and "plbert" in config:
        return (
            ModelType.TTS
        )  # Kokoro ships no model_type: its vocoder and PL-BERT blocks identify it

    from .scoring_engine import scoring_kind

    _scoring = scoring_kind(config, str(model_path))
    if _scoring == "head":
        return ModelType.CLASSIFIER
    if _scoring == "qwen3":
        return ModelType.RERANKER

    # Qwen3-VL retrieval models (Qwen3-VL-Embedding / Qwen3-VL-Reranker): these
    # share model_type=qwen3_vl + Qwen3VLForConditionalGeneration with a normal
    # generation VLM, so structure can't distinguish them — key off the name.
    # They serve POOLED embeddings / cross-encoder scores, NOT generation, so they
    # need VLEmbeddingEngine (mlx_embeddings), not Engine. Checked before the
    # generic vision_config→VLM path below.
    # Match the FULL path, not just p.name — an HF-cache path ends in a snapshot
    # hash dir (…/models--mlx-community--Qwen3-VL-Embedding-2B-8bit/snapshots/<hash>),
    # so p.name is the hash; the readable repo name lives upstream in the path.
    _path_lower = str(model_path).lower()
    _is_vl = "vl" in model_type or "vision_config" in config
    if engine_kind.is_embedding(
        model_type
    ):  # Google EmbeddingGemma 2: text/image/audio/video embedder
        return ModelType.EMBEDDING
    if "reranker" in _path_lower and _is_vl:
        return ModelType.RERANKER
    if "embedding" in _path_lower and _is_vl:
        return ModelType.EMBEDDING

    # Lance dual-expert tower models (ByteDance): config.json has
    # model_type=qwen2_5_vl + vision_config because LLM_UND is based on
    # Qwen2.5-VL, but these are image/video generation models, not VLM.
    # Signal: conversion_report.json with "lance" variant + vae.safetensors.
    if (p / "conversion_report.json").exists() and (p / "vae.safetensors").exists():
        try:
            with open(p / "conversion_report.json") as _cr:
                _variant = json.load(_cr).get("variant", "")
            if "lance" in _variant:
                if "video" in _variant or "video" in name_lower:
                    return ModelType.VIDEO
                return ModelType.IMAGE_GEN
        except (json.JSONDecodeError, OSError):
            pass

    # Depth estimation models (Depth Anything 3 / DA3Nested): non-standard
    # config.json with depth_anything_3 module paths, no standard model_type. No route serves depth,
    # so it is not an image generator: listed as one it was Studio's default image model.
    if not model_type or model_type == "":
        _model_name = config.get("model_name", "").lower()
        _config_str = json.dumps(config).lower()
        if any(
            k in name_lower for k in ("da3nested", "depth_anything", "depth-anything")
        ):
            return ModelType.ENCODER
        if "depth_anything" in _model_name or "depth_anything" in _config_str:
            return ModelType.ENCODER

    if kind := engine_kind.audio_kind_from_config(model_type, config, name_lower):
        return ModelType[kind]

    # Image gen: known diffusion model types
    if engine_kind.is_diffusion_type(model_type):
        return ModelType.IMAGE_GEN
    if "vae" in model_type:  # a bare VAE: a component, not a generator
        return ModelType.ENCODER
    if engine_kind.is_assistant_vlm(model_type):
        return ModelType.VLM
    if engine_kind.kind_from_architectures(architectures):
        return ModelType.IMAGE_GEN

    # Speech by architecture keywords, then by model_type (exact names, keyword rules, video task codes)
    kind = engine_kind.speech_kind_from_architectures(
        architectures
    ) or engine_kind.kind_from_model_type(model_type)
    if kind:
        return ModelType[kind]
    if engine_kind.is_video_name(name_lower):
        return ModelType.VIDEO

    # OCR models (e.g. GLM-OCR) carry a vision_config, so they MUST be detected
    # as OCR before the has_vision→VLM branch below — otherwise they load as a
    # generic VLM and /v1/ocr falls back to VLM-chat, producing garbage output
    # (the model needs OCREngine's task-prompt + vision handling). Found in live
    # testing: GLM-OCR returned empty markdown fences.
    if engine_kind.is_ocr(model_type, name_lower, architectures):
        return ModelType.OCR

    # Try mlx-lm — if it can import the model_type, it's supported
    remapped = engine_kind.remap(model_type)
    mlx_lm_supported = False
    try:
        importlib.import_module(f"mlx_lm.models.{remapped}")
        mlx_lm_supported = True
    except ImportError:
        pass

    # Also check mlx-vlm for VLM/Omni model types
    mlx_vlm_supported = False
    try:
        importlib.import_module(f"mlx_vlm.models.{remapped}")
        mlx_vlm_supported = True
    except ImportError:
        pass

    # Check for VLM indicators (works for both mlx-lm and mlx-vlm)
    has_vision = (
        "vision_config" in config
        or config.get("thinker_config", {}).get("vision_config") is not None
    )
    for arch in architectures:
        if engine_kind.is_vision_arch(arch):
            has_vision = True
    if engine_kind.is_vision_type(remapped):
        has_vision = True

    # an audio tower needs the processor and the media path as much as a vision one does
    hears = isinstance(config.get("audio_config"), dict) and (
        config.get("audio_token_id") is not None
    )
    if has_vision or hears or (mlx_vlm_supported and not mlx_lm_supported):
        return ModelType.VLM

    if not mlx_lm_supported and not mlx_vlm_supported:
        # Neither mlx-lm nor mlx-vlm supports this model_type: the directory name decides
        kind = engine_kind.kind_from_name(
            folder_name(p).lower(), engine_kind.NAME_RULES_UNSUPPORTED
        )
        return ModelType[kind] if kind else ModelType.LLM

    # Supported by mlx-lm or mlx-vlm, no vision indicators → standard LLM
    return ModelType.LLM


_keep_loaded: ContextVar[bool] = ContextVar("keep_loaded", default=False)


class WouldUnloadError(RuntimeError):
    """A load that was to push nothing out would have had to unload ``names``."""

    def __init__(self, model_id: str, names: list[str]):
        super().__init__(f"loading '{model_id}' would unload {', '.join(names)}")
        self.names = names


@contextlib.contextmanager
def keeping_loaded() -> Iterator[None]:
    """Loads made in this context unload no model: one that would raises ``WouldUnloadError`` with nothing unloaded."""
    token = _keep_loaded.set(True)
    try:
        yield
    finally:
        _keep_loaded.reset(token)


@dataclass
class ModelEntry:
    """Tracks a model's lifecycle in the pool."""

    model_id: str
    model_path: str
    model_type: ModelType = ModelType.LLM
    estimated_bytes: int = 0
    # Whatever the manager keeps resident (Engine, a ModalityEngine, DecisionEngine). The manager itself only
    # uses the ``ResidentModel`` contract (is_loaded / start / stop / has_active_requests); routers that
    # need a modality's own methods read it as Any, so the field is not narrowed to the Protocol.
    engine: Any = None
    last_access: float = 0.0
    # Ollama-style keep_alive for this model, seconds after its last use: None = the
    # server default (YUNSHU_MODEL_TTL_SECONDS), inf = keep loaded, 0 = unload when idle.
    keep_alive_s: float | None = None
    is_loading: bool = False
    is_pinned: bool = False
    is_loaded: bool = False
    load_error: str | None = None
    load_refusal: MemoryError | None = None  # the last load failed for memory
    first_bytes: int = (
        0  # what its first request needed, known since a load of it (0: not yet)
    )
    load_time: float = (
        0.0  # monotonic timestamp when model was loaded (for /models endpoint)
    )
    # Leases (ModelManager.lease / a request's LeaseScope): a non-forced unload
    # is refused while any is held.
    leases: int = 0
    # The request scopes among them.
    holders: list[LeaseScope] = field(default_factory=list)
    # A load or a request took memory while this model was idle, and macOS may have moved a part of the model to the SSD:
    # its next first token is slow then. Kept for ``TAKEN_SHOWN_S`` after its next use (see ``taken_from``).
    taken: dict[str, Any] | None = None
    # The ledger's weights claim of a loaded model (its ``estimated_bytes``); released on unload / failed load.
    lease: Lease | None = None
    # Device memory the last load added (None: not measured): what an unload waits to see go.
    held_bytes: int | None = None
    # What a load of it waits for now (status ``models[].waits_for``); None: nothing.
    waits_for: str | None = None
    _wait_logged: float = float("-inf")

    def raise_load_error(self) -> None:
        """For a request that waited for somebody else's load of this model."""
        refusal = self.load_refusal if self.load_error else None
        if isinstance(refusal, MemoryBusyError):
            raise MemoryBusyError(str(refusal), refusal.retry_after_s)
        if refusal is not None:
            raise MemoryAdmissionError(str(refusal))
        if self.load_error:
            raise RuntimeError(f"Model {self.model_id} load failed: {self.load_error}")

    def waits(self, why: str | None) -> None:
        self.waits_for = why
        now = time.monotonic()
        if why is None:
            self._wait_logged = float("-inf")
        elif now - self._wait_logged >= WAIT_LOG_S:
            self._wait_logged = now
            logger.warning("Loading '%s' waits: %s", self.model_id, why)


@dataclass(frozen=True)
class _NoRoom:
    """A load that must wait for memory or a model slot."""

    why: str


@dataclass
class _RoomWait:
    """One caller's wait for room, over all its polls."""

    since: float = 0.0
    ours: bool = True  # our own work holds the room (else: other programs)
    memory: bool = False  # memory is missing (else: a slot or the models' budget)
    began: bool = False  # it has looked for room once
    released: bool = False  # our caches were asked once
    gave_up_on_others: bool = False
    hold: Any = None  # PRESENCE.hold while an interactive request waits for memory


async def _to_the_end(work: Coroutine[Any, Any, None]) -> None:
    """Await ``work`` whole: a caller that is cancelled meanwhile (its client left) is cancelled when it is over. Its lock is
    held until then, so nobody sees a model that is half gone."""
    task = asyncio.ensure_future(work)
    cancel: asyncio.CancelledError | None = None
    # anyio (Starlette) cancels again in every turn of the loop until its task ends; behind the shield it waits instead
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                if not task.cancelled():
                    cancel = cancel or exc
            except Exception:
                break  # the task's own; raised below
    if cancel is not None:
        if not task.cancelled() and (failure := task.exception()) is not None:
            logger.warning("an unload whose caller was gone failed", exc_info=failure)
        raise cancel  # the caller's own: who sent it knows it by its message
    task.result()


class _Evictor:
    """The mechanism the ledger's eviction policy drives: unload the least-recently-used idle model. ``locked``:
    the caller already holds the manager lock (the post-load check); a poll takes it for the unload."""

    def __init__(self, manager: ModelManager, *, locked: bool) -> None:
        self._m = manager
        self._locked = locked

    def loaded_evictable(self) -> int:
        return self._m.loaded_evictable()

    async def evict_lru(self, exclude: str | None = None) -> str | None:
        m = self._m
        if self._locked:
            victim = m._find_lru_victim(exclude_model_id=exclude)
            if victim is None or not await m._unload_model_locked(victim.model_id):
                return None
            await m._settled()
            return victim.model_id
        async with m._lock:
            victim = m._find_lru_victim(exclude_model_id=exclude)
            if victim is None or not await m._unload_model_locked(victim.model_id):
                return None
            await m._settled()
            return victim.model_id


def _embedding_engine_spec(model_path: str) -> tuple[str, str] | None:
    """(module, class) of the dedicated embedding engine the config's model_type asks for, else None."""
    try:
        with open(Path(model_path) / "config.json") as f:
            return engine_kind.embedding_engine(json.load(f).get("model_type"))
    except (OSError, ValueError):
        return None


def _embedding_engine_class(model_path: str) -> Any:
    with open(Path(model_path) / "config.json") as f:
        config = json.load(f)
    from .scoring_engine import TextScoringEngine, scoring_kind

    if scoring_kind(config, model_path):
        return TextScoringEngine
    spec = _embedding_engine_spec(model_path)
    if spec is not None:
        module, name = spec
        return getattr(importlib.import_module(f".{module}", __package__), name)
    from .vl_embedding_engine import VLEmbeddingEngine

    return VLEmbeddingEngine


def idle_state(engine: ResidentModel | None) -> str:
    """Returns "idle", "active" or "unknown" for a resident engine (the ``ResidentModel`` probe). "unknown" (no
    ``has_active_requests``, or it raised) is never treated as idle: a non-forced unload refuses it and the
    LRU selector skips it, so an in-flight generation is never torn down."""
    probe = getattr(engine, "has_active_requests", None) if engine is not None else None
    if not callable(probe):
        return "unknown"
    try:
        return "active" if probe() else "idle"
    except Exception:  # noqa: BLE001 - cannot prove idle
        logger.debug("has_active_requests check failed; assuming active", exc_info=True)
        return "unknown"


def find_loaded_vlm(entries, model_path: str) -> Any:
    """The loaded Engine serving ``model_path`` among ``entries``, else None. The OCR
    engine reuses it instead of loading the same checkpoint a second time."""
    import os

    from .engine import Engine

    want = os.path.realpath(str(model_path))
    for entry in entries:
        engine = getattr(entry, "engine", None)
        if (
            isinstance(engine, Engine)
            and engine.is_loaded
            and os.path.realpath(str(entry.model_path)) == want
        ):
            return engine
    return None


def _diffusion_lm_blocker(model_path: str) -> str | None:
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    model_type = str(config.get("model_type", "")).lower().replace("-", "_")
    return engine_kind.diffusion_lm_blocker(model_type, Path(model_path).name)


async def instantiate_engine(
    model_type: ModelType | None,
    model_path: str,
    config: Any = None,
    shared_vlm: Any = None,
) -> Any:
    """Create AND start the engine matching ``model_type``. Shared by multi-model
    loading and single-model serving so every modality (TTS / ASR / VLM / IMAGE_GEN /
    EMBEDDING / RERANKER / OCR / LLM) is built with the right engine
    class — not just the few the single-model startup used to special-case. A checkpoint no engine can serve
    (a diffusion language model, a flat-layout image model) raises ``ModelLoadError`` here, before any weights load."""
    from .exceptions import ModelLoadError

    if model_type in (None, ModelType.LLM, ModelType.VLM):
        blocker = _diffusion_lm_blocker(model_path)
        if blocker:
            raise ModelLoadError(blocker, model_name=Path(model_path).name)
    if model_type == ModelType.IMAGE_GEN:
        blocker = engine_kind.image_layout_blocker(model_path)
        if blocker:
            raise ModelLoadError(blocker, model_name=Path(model_path).name)
    if model_type == ModelType.TTS:
        from .tts_engine import TTSEngine

        engine: Any = TTSEngine(model_path, config)
        await engine.start()
        return engine
    if model_type == ModelType.ASR:
        from .asr_engine import ASREngine

        engine = ASREngine(model_path, config)
        await engine.start()
        return engine
    if model_type == ModelType.VLM:
        from .engine import Engine

        engine = Engine(model_path, config)
        await engine.start()
        return engine
    if model_type == ModelType.DECISION:
        from .decision_engine import DecisionEngine

        decision_engine = DecisionEngine(model_path, config)
        await decision_engine.start()
        return decision_engine
    if model_type == ModelType.IMAGE_GEN:
        from .image_pipeline import create_pipeline_for_path

        engine = create_pipeline_for_path(model_path, config)
        await engine.start()
        return engine
    if model_type in (ModelType.EMBEDDING, ModelType.RERANKER, ModelType.CLASSIFIER):
        engine = _embedding_engine_class(model_path)(model_path, config)
        # TextScoringEngine derives is_reranker from its own head (num_labels/kind); only
        # the class-level embedding engines (VL/Gemma) take it from the detected role.
        from .scoring_engine import TextScoringEngine

        if hasattr(engine, "is_reranker") and not isinstance(engine, TextScoringEngine):
            engine.is_reranker = model_type == ModelType.RERANKER
        await engine.start()
        return engine
    if model_type == ModelType.VIDEO:
        from .h3.engine import H3VideoEngine

        engine = H3VideoEngine(model_path, config)
        await engine.start()
        return engine
    if model_type in (ModelType.DRAFTER, ModelType.ENCODER):
        what = (
            "a speculative-decoding drafter; it runs inside its target model (spec decode picks it up), "
            "not as a model of its own"
            if model_type is ModelType.DRAFTER
            else "an encoder that does not generate text (a masked language model or an RL agent's encoder)"
        )
        raise RuntimeError(f"'{model_path}' is {what}.")
    from .model_offer import REASONS, reason_left_out

    # positively not a model (used by name as a part of another): say so instead of failing inside a loader
    why = reason_left_out(model_path, model_type.name) if model_type else None
    if why in ("part", "weights_only", "former_packing"):
        raise RuntimeError(f"'{model_path}' cannot answer requests: {REASONS[why]}.")
    if model_type == ModelType.STS:
        raise RuntimeError(
            f"'{model_path}' is a {model_type.name.lower()} model; speech-to-speech is "
            "not supported (image generation, video generation (MiniMax-H3), LLM, VLM, ASR, TTS, "
            "OCR and embedding models are)."
        )
    if model_type == ModelType.OCR:
        from .ocr_engine import OCREngine

        engine = OCREngine(model_path, shared_vlm=shared_vlm)
        await engine.start()
        return engine
    from .engine import Engine

    engine = Engine(model_path, config)
    await engine.start()
    return engine


class ModelManager:
    """Manages multiple inference engines with memory-aware loading.

    Design decisions:
    - Uses asyncio.Lock (our engine is async-native)
    - Memory settle barrier with tighter polling
    - Per-model engine isolation
    - Per-model loading events so concurrent requests wait instead of failing
    - Post-load memory pressure check triggers LRU eviction
    """

    # Default threshold for post-load memory pressure eviction.
    # When MLX active memory exceeds this fraction of the max working set,
    # the manager will proactively evict the least-recently-used model.
    _MEMORY_PRESSURE_THRESHOLD = 0.90

    def __init__(
        self,
        max_memory_bytes: int | None = None,
        kv_reserve_ratio: float = 0.25,
        settle_timeout_s: float = 5.0,
        ttl_seconds: float | None = None,
        max_models: int = 0,
        memory_pressure_threshold: float = 0.90,
    ) -> None:
        # The one memory ledger of the process: weights leases, the residency budget, the pressure / eviction policy.
        self._ledger = get_ledger()
        # what the process holds once the models that just left are off it; None: nothing is awaited
        self._footprint_goal: int | None = None
        self._sparing = 0.0  # when idle models were last asked to go for a request
        self.max_memory_bytes = max_memory_bytes  # None = unlimited
        self.kv_reserve_ratio = kv_reserve_ratio
        self.settle_timeout_s = settle_timeout_s
        self.ttl_seconds = ttl_seconds
        self.max_models = max_models  # 0 = unlimited
        self.memory_pressure_threshold = memory_pressure_threshold

        self._entries: dict[str, ModelEntry] = {}
        self._lock = asyncio.Lock()
        self._sync_lock = threading.Lock()
        # Per-model loading events: concurrent requests for the same model
        # wait on this event instead of raising RuntimeError
        self._loading_events: dict[str, asyncio.Event] = {}
        self._cancelled_loads: set[str] = set()
        self._room_waiters: collections.Counter[str] = collections.Counter()
        self._eviction_stats: dict[str, int] = {
            "pressure_evictions": 0,
            "budget_evictions": 0,
            "slot_evictions": 0,
        }
        self._shutting_down = False
        self._loads: dict[
            str, Any
        ] = {}  # model_id -> the lease of its load while its files are read
        # Maintenance pause: {"reason", "since", "retry_after_s", "reload"} while set (pause_serving / resume_serving)
        self._paused: dict | None = None
        #: inference requests the gateway holds until the pause ends (``pause_serving(wait_s=)``)
        self.waiting_requests = 0
        # where the pause is kept across restarts (None: it lives in this process only)
        self._pause_file: Path | None = None

    def keep_pause_in(self, path: Path) -> None:
        """Save the maintenance pause in ``path`` and take up one saved there by an earlier process."""
        self._pause_file = path
        try:
            saved = json.loads(path.read_text())
            if float(saved["until"]) > time.time():
                self._paused = {
                    "reason": str(saved["reason"]),
                    "since": float(saved.get("since", time.time())),
                    "until": float(saved["until"]),
                    "retry_after_s": int(saved["retry_after_s"]),
                    "reload": [str(m) for m in saved["reload"]],
                }
                logger.warning(
                    "Serving stays paused (%s) from before the restart",
                    self._paused["reason"],
                )
            else:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("unreadable maintenance pause file %s", path, exc_info=True)

    def _save_pause(self) -> None:
        if self._pause_file is None:
            return
        try:
            if self._paused is None:
                self._pause_file.unlink(missing_ok=True)
            else:
                self._pause_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._pause_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._paused))
                tmp.replace(self._pause_file)
        except OSError:
            logger.warning("maintenance pause not saved", exc_info=True)

    def expire_pause(self) -> list[str]:
        """End a pause nobody renewed in time; returns the models to load again."""
        if self._paused is None or time.time() < self._paused["until"]:
            return []
        logger.warning(
            "Maintenance pause (%s) was not renewed: serving again",
            self._paused["reason"],
        )
        return self.resume_serving()

    @property
    def max_memory_bytes(self) -> int | None:
        """The residency budget (the ledger's one field; None = unlimited)."""
        return self._ledger.budget_bytes

    @max_memory_bytes.setter
    def max_memory_bytes(self, value: int | None) -> None:
        self._ledger.budget_bytes = value

    def used_bytes(self) -> int:
        """Bytes of the weights leases the ledger holds (loaded models' estimates)."""
        return self._ledger.total(Kind.WEIGHTS)

    @staticmethod
    def _get_mlx_executor():
        from .mlx_executor import get_mlx_executor

        return get_mlx_executor()

    def set_pinned(self, model_id: str, pinned: bool = True) -> bool:
        """Pin (or unpin) a registered model: a pinned model is never chosen for eviction. False when unknown."""
        with self._sync_lock:
            entry = self._entries.get(self._current_name(model_id))
            if entry is None:
                return False
            entry.is_pinned = pinned
            return True

    def register_model(
        self,
        model_id: str,
        model_path: str,
        estimated_bytes: int = 0,
        pinned: bool = False,
        model_type: ModelType | None = None,
    ) -> None:
        """Register a model (does not load it).

        Auto-detects model type from config files if not specified.
        Logs a warning if the model's estimated size exceeds the memory budget,
        but still registers it (it may be loadable after evicting others).
        """
        with self._sync_lock:
            if model_type is None:
                model_type = _detect_model_type(model_path)

            # Memory budget warning: if this single model exceeds the budget,
            # log early so operators know it will never fit
            if self.max_memory_bytes and estimated_bytes > self.max_memory_bytes:
                logger.warning(
                    "Model '%s' estimated size (%.1fGB) exceeds memory budget (%.1fGB) "
                    "— loading will fail unless budget is increased or other models evicted",
                    model_id,
                    estimated_bytes / (1 << 30),
                    self.max_memory_bytes / (1 << 30),
                )

            # Guard: never overwrite a loaded entry — would leak the engine's GPU memory
            # Also never overwrite a loading entry — would orphan the loading event
            # and cause concurrent get_engine() waiters to hang forever.
            existing = self._entries.get(model_id)
            if existing is not None and (existing.is_loaded or existing.is_loading):
                logger.warning(
                    "register_model('%s'): %s, skipping re-registration",
                    model_id,
                    "already loaded" if existing.is_loaded else "currently loading",
                )
                return

            # Preserve pinned status when re-registering an existing entry
            preserve_pinned = existing.is_pinned if existing is not None else False

            self._entries[model_id] = ModelEntry(
                model_id=model_id,
                model_path=model_path,
                estimated_bytes=estimated_bytes,
                is_pinned=pinned or preserve_pinned,
                model_type=model_type,
            )
            logger.info(f"Registered model: {model_id} (type={model_type.name})")

    def _held(self, entry: ModelEntry) -> bool:
        return entry.leases > 0

    @contextlib.asynccontextmanager
    async def lease(self, model_id: str, engine_config: EngineConfig | None = None):
        """Hold a model loaded from acquire to release (unload/TTL/eviction skip it)."""
        model_id = self._current_name(model_id)
        engine = await self._get_engine(model_id, engine_config)
        entry = self._entries[model_id]
        entry.leases += 1
        try:
            yield engine
        finally:
            entry.leases = max(0, entry.leases - 1)

    async def get_engine(
        self,
        model_id: str,
        engine_config: EngineConfig | None = None,
    ) -> Any:
        """Hand out the engine; inside a LeaseScope the request also holds a lease."""
        model_id = self._current_name(model_id)
        info = current_request_info.get()
        marks = getattr(info, "latency_marks", None)
        if marks is not None:
            marks.setdefault("model_lease_start", time.perf_counter())
        engine = await self._get_engine(model_id, engine_config)
        if marks is not None:
            marks["model_lease"] = time.perf_counter()
        scope = lease_scope_now()
        entry = self._entries.get(model_id)
        if scope is not None and entry is not None:
            scope.add(entry)  # no await between load completion and the lease
        return engine

    def hold_loaded(self, entry: ModelEntry) -> bool:
        """The request (or the session of a socket or a call) uses a model it found loaded: it holds it like one it asked
        for, so it cannot be unloaded between two turns. False: nothing holds it, no request is open here."""
        scope = lease_scope_now()
        return scope is not None and (scope in entry.holders or scope.add(entry))

    def hold_only(self, entries: list[ModelEntry]) -> None:
        """A session holds these models from now on, and none of those it held before besides."""
        scope = lease_scope_now()
        if scope is None:
            return
        for entry in entries:
            self.hold_loaded(entry)
        for entry in scope.entries():
            if entry not in entries:
                scope.drop(entry)

    def session_shortfall(self) -> int:
        """Bytes missing for a short reply beside the models this session holds, with all others gone; 0: they fit."""
        return self._ledger.reply_shortfall(FIRST_REQUEST_BYTES, lease_scope_now())

    def cancel_load(self, model_id: str) -> bool:
        """End a load: one that waits for room at its next look, an executing one by safe disposal (its MLX executor
        thread is never cancelled)."""
        entry = self._entries.get(model_id)
        if entry is None or not (entry.is_loading or self._room_waiters[model_id]):
            return False
        self._cancelled_loads.add(model_id)
        if (load := self._loads.get(model_id)) is not None:
            load.given_up.set()
        return True

    async def _get_engine(
        self,
        model_id: str,
        engine_config: EngineConfig | None = None,
    ) -> Any:
        """The model's engine, loaded if necessary. A load that finds no room waits for it instead of failing: the
        model that holds it may be in the middle of a request."""
        model_id = self._current_name(model_id)
        wait = _RoomWait()
        try:
            while True:
                got = await self._get_engine_once(model_id, engine_config, wait)
                if not isinstance(got, _NoRoom):
                    return got
                if not wait.since:
                    self._room_waiters[model_id] += 1
                await self._wait_for_room(self._entries[model_id], wait, got.why)
        finally:
            if (entry := self._entries.get(model_id)) is not None:
                entry.waits(None)
            if wait.hold is not None:
                wait.hold.leave()
            if wait.since:
                self._room_waiters[model_id] -= 1
                if not self._room_waiters[model_id]:
                    del self._room_waiters[model_id]
                    if model_id not in self._loading_events:
                        self._cancelled_loads.discard(model_id)

    async def _more_room(self, entry: ModelEntry, short: int) -> bool:
        """``LoadLease.more_room`` for a load of ``entry``, whose caller holds ``self._lock``: its weights are in memory and its
        test request lacks ``short`` bytes. Background work: no model an agent is expected back at. ``MemoryBusyError`` when
        the others stay for now, False when all of them would not be enough."""
        self._end_if_given_up(entry)
        order = self._eviction_order(exclude_model_id=entry.model_id)
        if background_now():
            order = [e for e in order if not self.expected_back_s(e)]
        gone = []
        for e in self._spare(order, max(1, short), must=True):
            if await self._unload_model_locked(e.model_id):
                self._eviction_stats["pressure_evictions"] += 1
                gone.append(e.model_id)
        await self._settled()
        if gone:
            logger.warning(
                "Unloaded %s: the first request of '%s' needs %.2f GiB more",
                ", ".join(gone),
                entry.model_id,
                short / GIB,
            )
            return True
        now, later, names = self._other_models((f"model:{entry.model_id}", None))
        if now + later >= short:  # else it never fits, and "again later" would be wrong
            raise MemoryBusyError(
                f"'{entry.model_id}' leaves no memory for a request, {short / GIB:.2f} GiB more must be free; other models "
                f"hold it ({names})",
                self._ledger.RETRY_AFTER_S,
            )
        return False

    def _other_models(
        self, asking: tuple[str | None, Any] | None
    ) -> tuple[int, int, str]:
        """``MemoryLedger.other_models``."""
        owner, scope = asking or (None, None)
        scope = scope or lease_scope_now()
        now = later = 0
        names = []
        for e in list(self._entries.values()):
            leaving = not e.is_loaded and e.lease is not None  # its memory comes back
            if not leaving and (
                not e.is_loaded
                or f"model:{e.model_id}" == owner
                or not self._may_leave(e, scope)
            ):
                continue
            idle = leaving or idle_state(e.engine) == "idle"
            if not leaving and self._only_background(e):
                # background rows stand still while a person waits: ended for the request, or in its way for good
                if callable(getattr(e.engine, "end_background", None)):
                    idle = True
                elif idle:
                    continue
            elif self._held(e):
                idle = False
            names.append(f"'{e.model_id}'")
            if idle:
                now += e.estimated_bytes
            else:
                later += e.estimated_bytes
        return now, later, ", ".join(names)

    async def _get_engine_once(
        self,
        model_id: str,
        engine_config: EngineConfig | None,
        wait: _RoomWait,
    ) -> Any:
        """Get an engine for the model, loading it if necessary; ``_NoRoom`` when it must wait for memory.

        Handles:
        - LRU eviction of other models if memory is tight
        - Concurrent load protection via per-model Event (waiters block
          until the first loader completes, instead of raising RuntimeError)
        - Memory settle barrier after unload
        - Different engine types (LLM, VLM, TTS, ASR, ImageGen)
        """
        if self._shutting_down:
            raise RuntimeError("ModelManager is shutting down, cannot get engine")
        paused = self.paused
        if paused is not None:
            from .exceptions import ServingPausedError

            raise ServingPausedError(paused["reason"], paused["retry_after_s"])
        entry = self._entries.get(model_id)
        if entry is None:
            raise KeyError(f"Model not registered: {model_id}")

        # Already loaded — snapshot under lock to prevent TOCTOU with unload
        with self._sync_lock:
            if entry.is_loaded and entry.engine is not None:
                resident = entry.engine
                entry.last_access = time.monotonic()
                return resident

        # Check if another coroutine is already loading this model.
        # Wait on the per-model event instead of raising RuntimeError.
        if entry.is_loading and model_id in self._loading_events:
            load_event = self._loading_events[model_id]
            logger.info(
                "Waiting for model '%s' load to complete (concurrent request)", model_id
            )
            await load_event.wait()
            # Re-check: the load may have succeeded or failed
            if entry.is_loaded and entry.engine is not None:
                entry.last_access = time.monotonic()
                return entry.engine
            entry.raise_load_error()
            raise KeyError(f"Model {model_id} not available after load attempt")

        await self._wait_for_other_loads(entry)
        async with self._lock:
            # Double-check after acquiring lock
            if entry.is_loaded and entry.engine is not None:
                entry.last_access = time.monotonic()
                return entry.engine

            if entry.is_loading:
                # Another holder of the lock is loading — wait on the
                # per-model event instead of raising RuntimeError.
                # This can happen when two coroutines race to acquire
                # self._lock after the outer is_loading check succeeds
                # for both (before either creates the loading event).
                load_event = self._loading_events.get(model_id)
                if load_event is not None:
                    logger.info(
                        "Inner is_loading race for '%s' — waiting on load event",
                        model_id,
                    )
                    # Release self._lock while waiting to avoid deadlock
                    # with the loader coroutine that also holds self._lock.
                    self._lock.release()
                    try:
                        await load_event.wait()
                    finally:
                        await self._lock.acquire()
                    if entry.is_loaded and entry.engine is not None:
                        entry.last_access = time.monotonic()
                        return entry.engine
                    entry.raise_load_error()
                    raise KeyError(f"Model {model_id} not available after load attempt")
                raise RuntimeError(f"Model {model_id} is already being loaded")

            why = await self._make_room(entry, wait)
            if why is not None:
                return _NoRoom(why)

            # Create per-model loading event so waiters can block on us
            load_event = asyncio.Event()
            self._loading_events[model_id] = load_event

            # Load using the appropriate engine type
            entry.is_loading = True
            entry.waits(None)
            notify_state_change()
            engine: Any = None
            counted = False  # entry.lease holds the weights in the ledger
            owned_model = None  # the model object registered in ModelRegistry
            try:
                # until they are resident the weights are a promise every other host's admission counts
                with (
                    self._ledger.loading(
                        f"load:{model_id}", entry.estimated_bytes, entry.waits
                    ) as load,
                    gpu_work(),
                ):
                    load.more_room = functools.partial(self._more_room, entry)
                    self._loads[model_id] = load
                    before_load = mx.get_active_memory()
                    try:
                        engine = await self._create_and_load_engine(
                            entry, engine_config
                        )
                    finally:
                        self._loads.pop(model_id, None)
                        entry.first_bytes = load.first or entry.first_bytes

                if model_id in self._cancelled_loads:
                    await engine.stop()
                    engine = None
                    raise RuntimeError("Model load cancelled")
                # the manager shut down while this load ran: nothing stops a resident engine later
                if self._shutting_down:
                    raise RuntimeError("Model manager is shutting down")

                entry.engine = engine
                entry.is_loaded = True
                entry.is_loading = False
                entry.last_access = time.monotonic()
                entry.load_time = time.time()  # wall-clock for /models endpoint
                entry.load_error = None
                notify_state_change()

                entry.lease = self._ledger.reserve(
                    f"model:{model_id}", Kind.WEIGHTS, entry.estimated_bytes
                )
                engine.weights_lease = entry.lease
                counted = True

                # Register model ownership in ModelRegistry to prevent
                # BatchKVCache conflicts when multiple engines share a model
                try:
                    from .model_registry import get_registry

                    model_obj = getattr(engine, "_model", None)
                    if model_obj is not None:
                        get_registry().acquire(
                            model_obj,
                            engine,
                            f"model_manager:{model_id}",
                        )
                        owned_model = model_obj
                except Exception:
                    logger.debug("model_registry acquire failed", exc_info=True)

                # Post-load cache clear (weight loading creates large
                # Metal buffer temporaries that stay in the buffer pool)
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    self._get_mlx_executor(),
                    lambda: (mx.synchronize(), mx.clear_cache(), return_freed_heap()),
                )
                added = mx.get_active_memory() - before_load
                entry.held_bytes = added if added > 0 else None

                # Post-load memory pressure check:
                # After loading a new model, actual MLX active memory may
                # exceed safe thresholds even when no explicit budget was set.
                # This triggers LRU eviction of the oldest idle model.
                await self._check_post_load_memory_pressure(exclude_model_id=model_id)

                logger.info(
                    f"Loaded model {model_id} "
                    f"({entry.model_type.name}, "
                    f"{entry.estimated_bytes / (1 << 30):.1f} GiB, "
                    f"total: {self.used_bytes() / (1 << 30):.1f} GB)"
                )

                return engine

            # a cancelled load (CancelledError) must not leave the entry loading
            except BaseException as e:
                entry.is_loading = False
                entry.is_loaded = False
                entry.engine = None
                entry.load_error = str(e) or type(e).__name__
                entry.load_refusal = e if isinstance(e, MemoryError) else None
                notify_state_change()
                logger.error(f"Failed to load model {model_id}: {e!r}")
                await self._dispose_failed_load(
                    model_id, entry, engine, counted, owned_model
                )
                engine = None  # the traceback frames must not keep the weights alive
                raise

            finally:
                # Signal any waiters that loading is done (success or failure)
                self._cancelled_loads.discard(model_id)
                load_event.set()
                self._loading_events.pop(model_id, None)

    async def _dispose_failed_load(
        self,
        model_id: str,
        entry: ModelEntry,
        engine: ResidentModel | None,
        counted: bool,
        owned_model: Any,
    ) -> None:
        """Undo what a load that failed after (part of) its work left behind: the engine that finished loading is
        stopped (its patches, caches and tables released), the memory counter and the registry claim are given
        back, and with no other model resident the upstream patches go back to stock. Never raises: the load's own
        error is the one the caller sees."""
        if engine is not None:
            try:
                result = engine.stop()
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # noqa: BLE001
                logger.warning(
                    "stopping the failed load of %s", model_id, exc_info=True
                )
        if owned_model is not None:
            try:
                from .model_registry import get_registry

                get_registry().release(owned_model, f"model_manager:{model_id}")
            except Exception:  # noqa: BLE001
                logger.debug("model_registry release failed", exc_info=True)
        if counted and entry.lease is not None:
            entry.lease.release()
            entry.lease = None
        # partial Metal buffers of the failed load stay in the pool until the cache is cleared
        gc.collect()
        last_model = not any(
            e.is_loaded for i, e in self._entries.items() if i != model_id
        ) and not any(i != model_id for i in self._loading_events)

        def _release() -> None:
            if last_model:
                from .kernels import install_registry

                install_registry.restore_all()
            mx.synchronize()
            mx.clear_cache()

        try:
            await asyncio.get_running_loop().run_in_executor(
                self._get_mlx_executor(), _release
            )
        except Exception:  # noqa: BLE001
            logger.debug("post-failure cache clear failed", exc_info=True)

    async def _create_and_load_engine(
        self,
        entry: ModelEntry,
        config: EngineConfig | None,
    ) -> Any:
        """Create the right engine type and load it."""
        asyncio.get_running_loop()
        shared = None
        if entry.model_type == ModelType.OCR:
            shared = find_loaded_vlm(self._entries.values(), entry.model_path)
        return await instantiate_engine(
            entry.model_type, entry.model_path, config, shared_vlm=shared
        )

    async def unload_model(self, model_id: str, force: bool = False) -> bool:
        """Unload a model and reclaim memory.

        Acquires self._lock for the critical section, then does the
        expensive GC/cache-clear outside the lock.

        Idempotent: safe to call on already-unloaded or non-existent models.
        ``force=True`` (shutdown) tears down even with active requests; the
        default skips an in-use model to avoid crashing an in-flight generation.

        Returns True if the model was actually unloaded, False if the unload was
        skipped (already unloaded / not found, or refused because the model has
        active requests). The caller relies on this to avoid reporting a
        false "unloaded" when the unload was actually a no-op/refusal.
        """
        async with self._lock:
            left = await self._unload_model_locked(model_id, force=force)
            if force:
                self._footprint_goal = None  # the server stops
            await self._settled()
            return left

    async def _unload_model_locked(self, model_id: str, force: bool = False) -> bool:
        """Internal unload — caller MUST hold self._lock. Returns True if unloaded.

        Unload sequence:
        - Stop engine, clear reference BEFORE settle barrier
        - gc.collect() + sync + clear_cache on MLX executor
        - Poll mx.get_active_memory() until Metal buffers released
        """
        entry = self._entries.get(model_id)
        if entry is None or not entry.is_loaded:
            return False
        if not force and _keep_loaded.get():
            return False  # the pressure checks of such a load leave the others too

        # CRITICAL: re-check active requests at the single unload choke
        # point (under the lock), so NO caller can tear down an in-use model. The
        # callers that select by _find_lru_victim check this, but the
        # the poll evictor (``_Evictor``) takes the lock per unload, not across victim selection and
        # unload (TOCTOU), and check_ttl never checked at all (last_access is only
        # updated at get_engine time, so a long stream has a stale timestamp).
        # Tearing down a model mid-generation crashes the in-flight request.
        # shutdown passes force=True.
        if not force and self._held(entry):
            logger.info("Skipping unload of '%s' — leased", model_id)
            return False
        if not force and entry.engine is not None:
            # FAIL SAFE: refuse a non-forced unload (TTL / memory-pressure / enforcer paths) of an engine
            # that cannot prove it is idle, instead of tearing down a model mid-generation. Force
            # unload (admin / shutdown) still proceeds.
            state = idle_state(entry.engine)
            if state == "unknown":
                logger.warning(
                    "Skipping non-forced unload of '%s' — engine type %s cannot prove it is idle "
                    "(no working has_active_requests).",
                    model_id,
                    type(entry.engine).__name__,
                )
                return False
            if state == "active":
                logger.warning(
                    "Skipping unload of '%s' — it has active requests (would "
                    "crash an in-flight generation).",
                    model_id,
                )
                return False

        # before the task below has its first turn: a request that comes in between must not be handed this engine
        entry.is_loaded = False
        try:
            await _to_the_end(self._leave(entry))
        except asyncio.CancelledError:
            self._footprint_goal = None  # nobody waits for it
            raise
        return True

    async def _leave(self, entry: ModelEntry) -> None:
        """The part of an unload that must not stop halfway: the engine, its weights and its lease go."""
        model_id = entry.model_id
        # Clean up any pending loading event
        load_event = self._loading_events.pop(model_id, None)
        if load_event is not None:
            load_event.set()

        notify_state_change()

        pre_unload_active = mx.get_active_memory()
        if self._footprint_goal is None:
            self._footprint_goal = process_footprint()
        try:
            settled = await self._stop_engine(entry, pre_unload_active)
            self._footprint_goal -= max(0, pre_unload_active - mx.get_active_memory())
        except BaseException:
            self._footprint_goal = None  # nobody waits for it
            raise
        finally:
            self._ledger.model_left()
            HostAdmission.forget_all()  # whoever waits for this memory reads it now
            if entry.lease is not None:
                entry.lease.release()
                entry.lease = None

        logger.info(
            f"Unloaded model {model_id} "
            f"(freed: {(pre_unload_active - mx.get_active_memory()) / (1 << 30):.1f}GB, "
            f"settled: {settled})"
        )

    async def _settled(self) -> None:
        """After one or more unloads: until macOS has taken their buffers off this process, by which the models' limit
        counts. It does so a moment after MLX has let go: 1.5 GiB 0.5 s later (12-24)."""
        until = time.monotonic() + SETTLE_S
        try:
            while (
                self._footprint_goal is not None
                and process_footprint() > self._footprint_goal + STILL_COUNTED_BYTES
                and time.monotonic() < until
            ):
                await asyncio.sleep(0.05)
        finally:
            self._footprint_goal = None

    async def _stop_engine(self, entry: ModelEntry, pre_unload_active: int) -> bool:
        """Stop the engine of a model that leaves and wait until MLX has let its buffers go; whether it has."""
        model_id, estimated_bytes = entry.model_id, entry.estimated_bytes
        if entry.engine is not None:
            # Release model ownership in ModelRegistry
            try:
                from .model_registry import get_registry

                model_obj = getattr(entry.engine, "_model", None)
                if model_obj is not None:
                    get_registry().release(
                        model_obj,
                        f"model_manager:{model_id}",
                    )
            except Exception:
                logger.debug("model_registry release failed", exc_info=True)

            # Unload any active LoRA adapters before stopping the engine.
            # Without this, the LoRA manager's state (active adapter refs,
            # memory tracking) is orphaned when the engine is destroyed,
            # and the memory callback points to a stale model_manager that
            # may have already been reused for a different model.
            try:
                lora_mgr = getattr(entry.engine, "_lora_manager", None)
                if lora_mgr is not None:
                    for adapter_id in list(lora_mgr._adapters.keys()):
                        try:
                            lora_mgr.unload_adapter(adapter_id)
                        except Exception:
                            logger.debug(
                                "LoRA unload failed during model eviction: %s",
                                adapter_id,
                                exc_info=True,
                            )
                    lora_mgr.set_memory_callback(None)
            except Exception:
                logger.debug("LoRA cleanup during model eviction failed", exc_info=True)

            try:
                _stop_result = entry.engine.stop()
                if asyncio.iscoroutine(_stop_result):
                    await _stop_result
            except Exception as e:
                logger.warning(f"Error stopping engine for {model_id}: {e}")
            entry.engine = None
            # Our own references would keep the model alive through the settle barrier below.
            model_obj = lora_mgr = _stop_result = None

        # Clear load_error so a subsequent load gets a clean slate
        entry.load_error = None
        entry.load_time = 0.0

        # Clear stale Prometheus gauge labels for this model to prevent
        # ghost metric series accumulating after model unload.
        try:
            from . import gateway_link

            gateway_link.metrics().clear_model_labels(model_id)
        except Exception:
            pass

        # Force GC + clear cache on MLX executor. With no model left (or loading), every upstream
        # class a load patched is put back too: the next load installs on stock classes instead
        # of inheriting this model's state. Another resident model keeps the patches it runs on.
        gc.collect()
        loop = asyncio.get_running_loop()
        last_model = not self._loading_events and not any(
            e.is_loaded for e in self._entries.values()
        )

        def _release_gpu_state() -> None:
            if last_model:
                from .kernels import install_registry

                try:
                    install_registry.restore_all()
                except Exception:
                    logger.warning("restoring upstream patches failed", exc_info=True)
            mx.synchronize()
            mx.clear_cache()
            return_freed_heap()

        await loop.run_in_executor(self._get_mlx_executor(), _release_gpu_state)

        # Memory settle barrier: poll until Metal buffers actually released
        # what the load really added, where it was measured: the estimate is a budget (weights on disk with a margin),
        # and a model that never held that much cannot give it back
        held = estimated_bytes
        if entry.held_bytes is not None:
            held = min(entry.held_bytes, estimated_bytes or entry.held_bytes)
        settle_tolerance = max(2 * 1024**3, int(held * 0.05))
        min_expected_freed = max(0, held - settle_tolerance)
        settled = False

        for _ in range(10):
            active_now = mx.get_active_memory()
            actual_freed = pre_unload_active - active_now
            # with no model left, nothing but the tolerance staying is settled whatever was expected
            if actual_freed >= min_expected_freed or (
                last_model and active_now <= settle_tolerance
            ):
                settled = True
                break
            await asyncio.sleep(0.5)
            gc.collect()
            await loop.run_in_executor(
                self._get_mlx_executor(),
                lambda: (mx.synchronize(), mx.clear_cache()),
            )
        return settled

    def _refuse_what_never_fits(self, entry: ModelEntry, needed: int) -> None:
        """``MemoryError`` when the load would not fit even with every other model gone that may go while the request that
        asks for it lives."""
        fixed = [e for e in self._loaded() if not self._may_leave(e)]
        if self.max_memory_bytes is not None:
            held = sum(e.estimated_bytes for e in fixed)
            if needed > self.max_memory_bytes - held:
                raise MemoryError(
                    f"Cannot free enough memory: '{entry.model_id}' needs {needed / GIB:.1f} GiB, pinned models "
                    f"and those this request uses hold {held / GIB:.1f} of the {self.max_memory_bytes / GIB:.1f} GiB budget"
                )
        if 0 < self.max_models <= len(fixed):
            raise MemoryError(
                f"Cannot free model slot: max_models={self.max_models} reached, all loaded models are pinned "
                "or used by this request"
            )

    def _loaded(self) -> list[ModelEntry]:
        return [e for e in self._entries.values() if e.is_loaded]

    @staticmethod
    def _may_leave(entry: ModelEntry, scope: LeaseScope | None = None) -> bool:
        """Evictable now or once other requests end: not pinned, not used by the request that asks or its session (it would
        wait for itself), and an engine that can say when it is idle."""
        return (
            not entry.is_pinned
            and (scope or lease_scope_now()) not in entry.holders
            and idle_state(entry.engine) != "unknown"
        )

    def _only_background(self, e: ModelEntry) -> bool:
        """Only requests of the background class hold ``e`` or run on it."""
        working = getattr(e.engine, "interactive_work", None)
        return (
            (self._held(e) or idle_state(e.engine) == "active")
            and e.leases == len(e.holders)
            and bool(e.holders)
            and all(h.background() for h in e.holders)
            and not (callable(working) and working())
        )

    def _held_by_background(self, exclude_model_id: str | None) -> list[ModelEntry]:
        """The models only background requests use, least recently used first. Their rows are paused while the user's
        request waits, so they would never end by themselves; the engine can end them (``end_background``)."""

        def only_background(e: ModelEntry) -> bool:
            return (
                e.is_loaded
                and not e.is_loading
                and e.model_id != exclude_model_id
                and self._may_leave(e)
                and callable(getattr(e.engine, "end_background", None))
                and e.leases == len(e.holders)
                and all(h.background() for h in e.holders)
                and (self._held(e) or idle_state(e.engine) == "active")
                and not e.engine.interactive_work()
            )

        return sorted(
            filter(only_background, self._entries.values()),
            key=lambda e: e.last_access,
        )

    async def _make_room(self, entry: ModelEntry, wait: _RoomWait) -> str | None:
        """Room for ``entry``'s weights: in the residency budget, in the model slots, and in the memory that is free now
        (every other request's promise and our caches counted). Gives back caches, then the idle models whose loss is
        smallest, then models only background requests use (those end with a retryable error). None when there is room; else why not yet, with nothing evicted. Caller MUST hold ``self._lock``."""
        needed = entry.estimated_bytes + self._kv_reserve_bytes(entry)
        self._refuse_what_never_fits(entry, needed)
        wait.ours, wait.memory = True, False
        if not wait.began:
            # how a model is served may be chosen by what is free while it loads (its n-gram table, a draft head), and stays so
            wait.began = True
            self._ledger.let_weights_go()
        background = background_now()
        if background and PRESENCE.interactive_present():
            return "an interactive request is served"
        order = self._eviction_order(exclude_model_id=entry.model_id)
        if background:
            order = [e for e in order if not self.expected_back_s(e)]
        paused = [] if background else self._held_by_background(entry.model_id)
        order += paused
        take = 0
        if self.max_memory_bytes is not None:
            plan = plan_fit(
                needed,
                self.max_memory_bytes,
                self.used_bytes(),
                [(e.model_id, e.estimated_bytes) for e in order],
            )
            if plan.verdict == "wont_fit":
                return "a model that is in use holds the memory it needs"
            take = by_budget = len(plan.would_evict)
        else:
            by_budget = 0
        if self.max_models > 0:
            take = max(take, len(self._loaded()) - self.max_models + 1)
        if take > len(order):
            return "every model slot is taken by a model in use"
        victims = order[:take]
        freed = sum(e.estimated_bytes for e in victims)
        short = self._ledger.load_shortfall(entry.estimated_bytes - freed)
        if short > 0 and self._ledger.let_weights_go():
            wait.memory = (
                True  # what is still wired is in no reading: no model goes before it is
            )
            return "the idle models are being released"
        if short > 0 and not wait.released and self._ledger.evictable_bytes() > 0:
            wait.released = True  # once per wait: looking again must not empty the prefix cache entry by entry
            await self._ledger.areclaim(short)
            short = self._ledger.load_shortfall(entry.estimated_bytes - freed)
        if short > 0 and self._ledger.coming_bytes() > 0:
            wait.memory = True  # the cache gave it back; it is free once the SSD has it: no model goes for it
            return "the prefix cache is being written to the SSD"
        kept = [e for e in order[take:] if e not in paused]
        if short > 0:
            more = self._spare(kept, short, must=True) or kept
            victims += more
            short -= sum(e.estimated_bytes for e in more)
            for e in order[take:]:
                # background rows give their memory up first; their model goes only if that is not enough
                if short <= 0 or PRESENCE.background_holds_memory():
                    break
                if e in paused:
                    victims.append(e)
                    short -= e.estimated_bytes
        if short <= 0:
            # it fits when macOS compresses idle memory. If that is mostly an idle model of ours, unload that instead
            freed = sum(e.estimated_bytes for e in victims)
            ours = self._ledger.load_shortfall(
                entry.estimated_bytes - freed, keep_ours=True
            )
            if ours >= COMPRESS_FREELY_BYTES:
                if background and self._agent_away(entry.model_id):
                    return "an agent's next turn needs the memory"
                rest = [e for e in kept if e not in victims]
                instead = self._spare(rest, ours, must=False)
                if not instead:
                    self._left_to_macos(ours, f"loading {entry.model_id}", but=victims)
                victims += instead
        else:
            wait.ours = self._ledger.working() or any(
                self._held(e) or idle_state(e.engine) == "active"
                for e in self._loaded()
            )
            wait.memory = True
            if wait.ours or not wait.gave_up_on_others:
                return f"{short / GIB:.1f} GiB more must be free first"
            # only other programs hold it: macOS can take it back from them, as it always did for a load
            logger.warning(
                "Loading '%s' although %.1f GiB less than it needs is free: other programs hold the memory",
                entry.model_id,
                short / GIB,
            )
        lacks = self._first_request_lacks(entry, background, victims)
        if lacks > 0:
            rest = [e for e in kept if e not in victims]
            if background:
                if some := self._spare(rest, lacks, must=True):
                    victims += some
                elif self._other_models(None)[1]:
                    return "other models hold the memory its first request needs"
                elif self._agent_away(entry.model_id):
                    return "an agent's next turn needs the memory"
            elif (idle := sum(e.estimated_bytes for e in rest)) < lacks:
                # no file is read for a model that could not be used. (Idle ones go inside the load, for what is really missing.)
                _, later, names = self._other_models(None)
                if lacks <= idle + later:
                    wait.ours = wait.memory = True
                    return f"its first request needs {lacks / GIB:.2f} GiB more, which other models hold ({names})"
                self._refuse_if_never(entry, idle + later)
        if victims and _keep_loaded.get():
            raise WouldUnloadError(entry.model_id, [e.model_id for e in victims])
        ending = [e for e in victims if e in paused]
        if ending:
            for e in ending:
                e.engine.end_background()
            names = ", ".join(f"'{e.model_id}'" for e in ending)
            return f"the background work on {names} is being ended"
        for n, e in enumerate(victims):
            # it refuses (and frees nothing) for an engine it cannot prove idle: a request came meanwhile
            if not await self._unload_model_locked(e.model_id):
                await self._settled()
                return f"'{e.model_id}' is in use again"
            kind = "budget" if n < by_budget else "slot" if n < take else "pressure"
            self._eviction_stats[f"{kind}_evictions"] += 1
        await self._settled()
        return None

    def _end_if_given_up(self, entry: ModelEntry) -> None:
        """``RuntimeError`` when nobody waits for this load any more."""
        info, scope = current_request_info.get(), lease_scope_now()
        if (
            getattr(info, "cancel_requested", False)
            or entry.model_id in self._cancelled_loads
            or (scope is not None and scope.gone())
        ):
            raise RuntimeError("Model load cancelled")

    async def _wait_for_other_loads(self, entry: ModelEntry) -> None:
        """One model is loaded at a time. No limit of its own: the load in front has its room already, it ends when its files
        are read and its test request, 120 s at most, is over; a limit here would refuse a load behind a big model that is
        only slow to read. It ends when the client leaves."""
        while others := [m for m in self._loading_events if m != entry.model_id]:
            entry.waits(f"'{others[0]}' is being loaded")
            self._end_if_given_up(entry)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._loading_events[others[0]].wait(), ROOM_POLL_S
                )

    def _first_request_lacks(
        self, entry: ModelEntry, background: bool, victims: list[ModelEntry]
    ) -> int:
        """Bytes missing for the first request of ``entry`` beside its weights once ``victims`` are gone. Unknown before its
        first load: background work then asks for what most models need, a person's load for the least any needs."""
        if not entry.model_type.needs_kv:
            return 0
        guess = FIRST_REQUEST_BYTES if background else FIRST_REQUEST_LEAST
        freed = sum(e.estimated_bytes for e in victims)
        need = entry.estimated_bytes + (entry.first_bytes or guess) - freed
        return self._ledger.load_shortfall(need)

    def _refuse_if_never(self, entry: ModelEntry, others: int) -> None:
        """``MemoryAdmissionError`` when the models' limit has no room for ``entry`` and its first request, even without the
        ``others``. What other programs hold is not judged here, they may give it back."""
        limit = self._ledger.ceiling_free()
        if limit is None or not entry.first_bytes:
            return
        room = limit + others + self._ledger.evictable_bytes()
        need = entry.estimated_bytes + entry.first_bytes
        if need > room:
            raise MemoryAdmissionError(
                f"'{entry.model_id}' needs {need / GIB:.1f} GiB with its first request, and the memory limit leaves "
                f"{room / GIB:.1f} GiB for it even without the other models"
            )

    async def _wait_for_room(
        self, entry: ModelEntry, wait: _RoomWait, why: str
    ) -> None:
        """One poll of a load that has no room yet (``self._lock`` is free meanwhile). Bounded: a load held by our own work
        ends as busy after ``HOLD_MAX_S``, one held by other programs stops waiting for them after ``IDLE_WAIT_S``."""
        now = time.monotonic()
        if not wait.since:
            wait.since = now
        entry.waits(why)
        if not wait.memory or background_now():
            if wait.hold is not None:
                wait.hold.leave()
                wait.hold = None
        elif wait.hold is None:
            wait.hold = PRESENCE.hold()  # background rows give memory up
        self._end_if_given_up(entry)
        waited = now - wait.since
        if not wait.ours and waited >= IDLE_WAIT_S:
            wait.gave_up_on_others = True
        # a background load waits for the user's work without a bound, as its rows do
        paused = background_now() and (
            PRESENCE.interactive_present() or self._agent_away(entry.model_id)
        )
        if paused:
            wait.since = now
        elif waited >= self._ledger.HOLD_MAX_S:
            raise MemoryBusyError(
                f"Loading '{entry.model_id}' waited {waited:.0f} s for room ({why}); "
                f"retry in {self._ledger.RETRY_AFTER_S} s",
                self._ledger.RETRY_AFTER_S,
            )
        await asyncio.sleep(ROOM_POLL_S)

    def _agent_away(self, but: str) -> bool:
        """An agent runs its tools and is expected back at a loaded model other than ``but``."""
        return any(
            e.model_id != but and self.expected_back_s(e) > 0 for e in self._loaded()
        )

    def _kv_reserve_bytes(self, entry: ModelEntry) -> int:
        """KV headroom the load-time check adds to the weights: zero for a model that keeps no KV."""
        if not entry.model_type.needs_kv:
            return 0
        return int(entry.estimated_bytes * self.kv_reserve_ratio)

    def fit_check(self, model_id: str) -> dict:
        """Dry run of the residency budget a load is judged by first (``_make_room``; what is free on the Mac at that
        moment is judged by the load itself).

        Same arithmetic, nothing mutated: weights estimate plus the KV reserve against the
        budget minus what is loaded; if that does not fit, LRU victims (the ones the real
        path may evict: loaded, unpinned, not leased, provably idle) are added up in the
        order the load would evict them. Verdicts: ``fits`` (room left over), ``tight``
        (fits with under 5% of the budget spare, only after evicting, or once a model in use is free), ``wont_fit``.
        Raises KeyError for an unknown model.
        """
        entry = self._entries[model_id]
        required = int(entry.estimated_bytes)
        kv = self._kv_reserve_bytes(entry)
        needed = required + kv
        used = self.used_bytes()
        out: dict = {
            "model": model_id,
            "weights_bytes": required,
            "kv_reserve_bytes": kv,
            "needed_bytes": needed,
            "budget_bytes": self.max_memory_bytes,
            "used_bytes": used,
            "free_bytes": None,
            "would_evict": [],
            "loaded": bool(entry.is_loaded),
            "basis": {
                "estimated": True,
                "kv": f"reserve ratio {self.kv_reserve_ratio:g} of weights",
            },
        }
        if entry.is_loaded:
            out["verdict"] = "fits"
            out["reason"] = "already loaded"
            return out
        if self.max_memory_bytes is None:
            out["verdict"] = "fits"
            out["reason"] = "no memory budget configured"
            return out
        try:
            self._refuse_what_never_fits(entry, needed)
        except MemoryError as exc:
            out.update(
                verdict="wont_fit",
                reason=str(exc),
                free_bytes=int(self.max_memory_bytes) - used,
            )
            return out
        plan = plan_fit(
            needed,
            int(self.max_memory_bytes),
            used,
            [
                (e.model_id, e.estimated_bytes)
                for e in self._eviction_order(exclude_model_id=model_id)
            ],
        )
        if plan.verdict == "wont_fit":
            out.update(
                verdict="tight",
                reason="waits until a model that is in use now can be unloaded",
                free_bytes=plan.free_bytes,
            )
            return out
        out["free_bytes"] = plan.free_bytes
        out["verdict"] = plan.verdict
        out["reason"] = plan.reason
        if plan.would_evict:
            out["would_evict"] = list(plan.would_evict)
            out["free_bytes_after_evict"] = plan.free_after_bytes
        return out

    async def _check_post_load_memory_pressure(
        self, exclude_model_id: str | None = None
    ) -> None:
        """After a load, evict idle LRU models while the process is over its limits (the ledger's one eviction
        trigger: active memory over the residency budget, or at the working-set pressure threshold). Catches an
        unlimited budget, an inaccurate estimate and a new model that alone uses most of the working set.

        Caller MUST hold ``self._lock``.
        """
        evicted = await self._ledger.enforce(
            _Evictor(self, locked=True),
            threshold=self.memory_pressure_threshold,
            exclude=exclude_model_id,
        )
        self._eviction_stats["pressure_evictions"] += len(evicted)

    def loaded_evictable(self) -> int:
        return sum(1 for e in self._entries.values() if e.is_loaded and not e.is_pinned)

    async def sweep_loop(self, poll_s: float = 2.0) -> None:
        """The manager's one background loop: the ledger's eviction policy over the residency budget, then the
        keep-alive / TTL unload. Runs until cancelled."""
        loop = asyncio.get_running_loop()

        def spare(missing: Callable[[], int], least: int | None) -> None:
            # any thread; a held request asks at every poll
            now = time.monotonic()
            if now - self._sparing >= SPARE_EVERY_S:
                self._sparing = now
                asyncio.run_coroutine_threadsafe(
                    self.unload_idle_models(missing, least), loop
                )

        self._ledger.unload_idle_models = spare
        self._ledger.other_models = self._other_models
        while True:
            try:
                if self.max_memory_bytes:
                    evicted = await self._ledger.enforce(_Evictor(self, locked=False))
                    self._eviction_stats["pressure_evictions"] += len(evicted)
                await self.check_ttl()
                for model_id in self.expire_pause():
                    try:
                        await self._get_engine(model_id)
                    except Exception:  # noqa: BLE001 - the model loads on demand instead
                        logger.warning(
                            "reload of %s after the pause failed",
                            model_id,
                            exc_info=True,
                        )
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.error("model manager sweep failed", exc_info=True)
            await asyncio.sleep(poll_s)

    def _left_to_macos(
        self, nbytes: int, by: str, *, but: Iterable[ModelEntry] = ()
    ) -> None:
        """Note on our idle models that macOS may compress a part of them for ``by``: at most ``nbytes`` in all. Without it
        the slow first token that follows has no reason anybody can see."""
        idle = [
            e
            for e in self._loaded()
            if e not in but and not self._held(e) and idle_state(e.engine) == "idle"
        ]
        if not idle:
            return
        for e in idle:
            e.taken = {"at": time.time(), "since": time.monotonic(), "by": by}
            e.taken["bytes_at_most"] = min(nbytes, e.estimated_bytes)
        logger.warning(
            "Memory: up to %.1f GiB of idle models (%s) may be moved to the SSD for %s; the first token after that is slower",
            nbytes / GIB,
            ", ".join(e.model_id for e in idle),
            by,
        )

    @staticmethod
    def taken_from(entry: ModelEntry) -> dict[str, Any] | None:
        """What ``_left_to_macos`` noted, until a minute after the model was used again."""
        t = entry.taken
        if t is None or not entry.is_loaded:
            return None
        used = entry.last_access
        if used > t["since"] and time.monotonic() - used > TAKEN_SHOWN_S:
            return None
        return {k: t[k] for k in ("at", "by", "bytes_at_most")}

    def _spare(
        self, order: list[ModelEntry], missing: int, *, must: bool
    ) -> list[ModelEntry]:
        """``_least_loss`` among the models no agent is expected back at, if those are enough; else among all."""
        free = [e for e in order if not self.expected_back_s(e)]
        enough = sum(e.estimated_bytes for e in free) >= missing
        return self._least_loss(free if enough else order, missing, must=must)

    @staticmethod
    def _least_loss(
        order: list[ModelEntry], missing: int, *, must: bool
    ) -> list[ModelEntry]:
        """The idle models to unload for ``missing`` bytes: the set with the smallest size that gives them back, of equal
        ones the least recently used. Empty when all of them are not enough. ``must`` False: empty as well when less than
        ``UNLOAD_SHARE`` of that set is missing; it is cheaper then to let macOS compress that part."""
        # of any number of models: the oldest that are enough, without those that turn out not to be needed
        best: list[ModelEntry] = []
        size = 0
        for e in order:
            if size >= missing:
                break
            best.append(e)
            size += e.estimated_bytes
        if size < missing:
            return []
        for e in sorted(best, key=lambda e: -e.estimated_bytes):
            if size - e.estimated_bytes >= missing:
                best.remove(e)
                size -= e.estimated_bytes
        for n in range(1, len(order[:LEAST_LOSS_MODELS]) + 1):
            for some in itertools.combinations(order[:LEAST_LOSS_MODELS], n):
                total = sum(e.estimated_bytes for e in some)
                if missing <= total < size:
                    best, size = list(some), total
        return best if must or missing >= UNLOAD_SHARE * size else []

    async def unload_idle_models(
        self, missing: Callable[[], int], least: int | None
    ) -> list[str]:
        """Unload models nobody uses for a request that lacks ``missing()`` bytes, asked again here: the request may have
        been served or have left meanwhile. ``least``: see ``MemoryLedger.unload_idle_models``. Returns the ids."""
        gone: list[str] = []
        async with self._lock:
            short = missing()
            if short <= 0:
                return gone
            order = self._eviction_order()
            some = self._spare(order, short, must=least is not None)
            if least is not None:
                some = some or self._spare(order, least, must=True)
                if not some:
                    # with those only background requests hold: they end now, and the next look finds their models idle
                    paused = self._held_by_background(None)
                    for e in self._spare(order + paused, least, must=True):
                        if e in paused:
                            e.engine.end_background()
            elif not some:
                self._left_to_macos(short, "a request")
            for e in some:
                if await self._unload_model_locked(e.model_id):
                    gone.append(e.model_id)
                    self._eviction_stats["pressure_evictions"] += 1
            await self._settled()
        if gone:
            logger.warning(
                "Unloaded %s: a request needs %.1f GiB more",
                ", ".join(gone),
                short / GIB,
            )
        return gone

    async def _evict_lru_model(self) -> str | None:
        """Evict the least-recently-used non-pinned, idle model.

        Public wrapper around ``_find_lru_victim`` + ``_unload_model_locked``
        so callers (e.g. periodic TTL checks, manual admin triggers) can
        request a single LRU eviction without knowing internal state.

        Returns the model_id of the evicted model, or None if nothing was
        eligible for eviction.
        """
        async with self._lock:
            victim = self._find_lru_victim()
            if victim is None:
                return None
            # report the eviction only if it actually happened (the unloader
            # can refuse). Returning victim.model_id on a refusal was a false positive.
            if not await self._unload_model_locked(victim.model_id):
                return None
            await self._settled()
            return victim.model_id

    def console_impact(self, model_id: str) -> dict:
        """Read-only advisory preview; load rechecks idleness and actual memory."""
        entry = self._entries.get(model_id)
        if entry is None:
            raise KeyError(model_id)
        needed = entry.estimated_bytes + self._kv_reserve_bytes(entry)
        memory = self.used_bytes()
        slots = sum(e.is_loaded for e in self._entries.values())
        excluded = {model_id}
        victims = []
        while not entry.is_loaded and (
            (
                self.max_memory_bytes is not None
                and memory + needed > self.max_memory_bytes
            )
            or (self.max_models > 0 and slots >= self.max_models)
        ):
            victim = self._find_lru_victim(exclude_model_id=model_id, excluded=excluded)
            if victim is None:
                break
            excluded.add(victim.model_id)
            victims.append(victim.model_id)
            memory -= victim.estimated_bytes
            slots -= 1
        blocked = not entry.is_loaded and (
            (
                self.max_memory_bytes is not None
                and memory + needed > self.max_memory_bytes
            )
            or (self.max_models > 0 and slots >= self.max_models)
        )
        return {
            "object": "yunshu.model.impact",
            "model": model_id,
            "unload": {
                "in_flight_policy": "reject",
                "waits": False,
                "interrupts": False,
            },
            "load": {
                "would_evict": victims,
                "blocked": blocked,
                "advisory": True,
                "post_load_pressure": "rechecked_after_load",
            },
        }

    def _eviction_order(
        self, exclude_model_id: str | None = None, *, excluded: set[str] | None = None
    ) -> list[ModelEntry]:
        """The models an eviction may take, least recently used first: loaded, unpinned, not loading, not leased and
        PROVABLY idle, those an agent is expected back at last (the unloader refuses anything else, and nominating one it would refuse livelocks a load
        holding ``self._lock``). ``exclude_model_id`` skips a model the caller must not evict (the one JUST loaded
        has no active requests yet, so it would otherwise be a valid victim and evict ITSELF). The one list the load
        path, ``fit_check`` and the console preview all read."""
        victims = [
            e
            for e in list(self._entries.values())
            if e.is_loaded
            and not e.is_pinned
            and not e.is_loading
            and e.model_id != exclude_model_id
            and e.model_id not in (excluded or ())
            and not self._held(e)
        ]
        safe = [v for v in victims if idle_state(v.engine) == "idle"]
        return sorted(safe, key=lambda e: (self.expected_back_s(e) > 0, e.last_access))

    def expected_back_s(self, entry: ModelEntry) -> float:
        """For how long yet an agent that runs its tools is expected back at this model (0: none is). Until then other
        idle models go first, and no background load takes its place. A person's load or request still may."""
        return self._ledger.expected_back_s(f"model:{entry.model_id}")

    def note_reply(self, model: str, prompt_tokens: int, *, goes_on: bool) -> None:
        """An interactive reply of ``model`` has ended (``MemoryLedger.note_reply``)."""
        model_id = self.resolve_model_id(model)
        if model_id is not None:
            self._ledger.note_reply(f"model:{model_id}", prompt_tokens, goes_on=goes_on)

    def _find_lru_victim(
        self, exclude_model_id: str | None = None, *, excluded: set[str] | None = None
    ) -> ModelEntry | None:
        order = self._eviction_order(exclude_model_id, excluded=excluded)
        return order[0] if order else None

    @property
    def loaded_count(self) -> int:
        """Number of currently loaded models."""
        return sum(1 for e in self._entries.values() if e.is_loaded)

    def list_models(self) -> list[dict]:
        """Return status of all registered models."""
        return [
            {
                "id": e.model_id,
                "type": e.model_type.name,
                "loaded": e.is_loaded,
                "pinned": e.is_pinned,
                "loading": e.is_loading,
                "size_gb": e.estimated_bytes / (1 << 30),
                "size_bytes": int(e.estimated_bytes),
                "last_access": e.last_access,
                "error": e.load_error,
            }
            for e in self._entries.values()
        ]

    def effective_keep_alive(self, entry: ModelEntry) -> float | None:
        """Seconds a loaded model may sit idle: its own keep_alive, else the server TTL
        (None or inf: never unloaded on idleness)."""
        ka = entry.keep_alive_s if entry.keep_alive_s is not None else self.ttl_seconds
        if ka is None or ka == float("inf"):
            return None
        return ka

    def set_keep_alive(self, model_id: str, seconds: float | None) -> bool:
        """Set a model's keep_alive (see ModelEntry.keep_alive_s); the idle clock
        restarts now. Returns False for an unknown model."""
        resolved = self.resolve_model_id(model_id)
        entry = self._entries.get(resolved) if resolved else None
        if entry is None:
            return False
        entry.keep_alive_s = seconds
        entry.last_access = time.monotonic()
        return True

    def expires_in(self, entry: ModelEntry) -> float | None:
        """Seconds until the idle unload of a loaded model (None: never)."""
        ka = self.effective_keep_alive(entry)
        if ka is None or not entry.is_loaded or entry.is_pinned:
            return None
        return max(entry.last_access + ka - time.monotonic(), 0.0)

    async def check_ttl(self) -> list[str]:
        """Unload models idle longer than their keep_alive / TTL. Returns unloaded IDs."""
        unloaded = []
        async with self._lock:
            now = time.monotonic()
            candidates = [
                e
                for e in self._entries.values()
                if e.is_loaded
                and not e.is_pinned
                and (ka := self.effective_keep_alive(e)) is not None
                and e.last_access <= now - ka
            ]
            for entry in candidates:
                ka = self.effective_keep_alive(entry)
                # Re-check: a concurrent access may have updated last_access
                if ka is None or entry.last_access > time.monotonic() - ka:
                    continue
                if await self._unload_model_locked(entry.model_id):
                    unloaded.append(entry.model_id)
            await self._settled()
        return unloaded

    @property
    def memory_usage(self) -> dict:
        return {
            "current_gb": self.used_bytes() / (1 << 30),
            "current_bytes": int(self.used_bytes()),
            "max_gb": (self.max_memory_bytes or 0) / (1 << 30),
            "max_bytes": int(self.max_memory_bytes or 0),
            "models_loaded": sum(1 for e in self._entries.values() if e.is_loaded),
            "models_registered": len(self._entries),
        }

    def get_entry(self, model_id: str) -> ModelEntry | None:
        """Get entry for a specific model."""
        return self._entries.get(model_id)

    def list_entries(self) -> list[ModelEntry]:
        """Return all registered model entries."""
        return list(self._entries.values())

    def unregister_model(self, model_id: str) -> bool:
        """Remove a model registration (must not be loaded).

        Returns True if the model was removed, False if not found.
        Raises ValueError if the model is still loaded.
        """
        with self._sync_lock:
            entry = self._entries.get(model_id)
            if entry is None:
                return False
            if entry.is_loaded:
                raise ValueError(
                    f"Cannot unregister loaded model '{model_id}'. Unload first."
                )
            # also refuse while LOADING — symmetric with register_model's
            # is_loading guard (line ~345). Deleting the entry mid-load orphans the
            # in-flight loader's local `entry` reference: the load completes outside
            # _entries, so (1) the weights lease accounts a
            # model that no longer exists → permanent drift that eventually blocks all
            # future loads, (2) the loaded engine is never reachable by shutdown()/
            # eviction → engine.stop() never runs (GPU/thread leak), and (3) the
            # finally's `_loading_events.pop(model_id)` can pop a re-registered model's
            # NEW event → fresh waiters hang. Force an unload (or wait) first.
            if entry.is_loading:
                raise ValueError(
                    f"Cannot unregister loading model '{model_id}'. Wait for load or unload first."
                )
            del self._entries[model_id]
        logger.info("Unregistered model: %s", model_id)
        return True

    def discover_models(self, models_dir: str) -> int:
        """Scan a directory for model subdirectories and auto-register them.

        Auto-detect model type from config files.
        Returns the number of models discovered.
        """
        models_path = Path(models_dir)
        if not models_path.exists():
            return 0

        count = 0
        for subdir in sorted(models_path.iterdir()):
            if not subdir.is_dir():
                continue

            has_config = (subdir / "config.json").exists()
            has_weights = any(subdir.glob("*.safetensors"))
            has_nested_weights = any(subdir.rglob("*.safetensors"))
            has_model_index = (subdir / "model_index.json").exists()
            has_diffusion_dirs = all(
                (subdir / d).is_dir() for d in ("transformer", "vae", "text_encoder")
            )
            if not (
                has_config
                or has_weights
                or has_nested_weights
                or has_model_index
                or has_diffusion_dirs
            ):
                continue
            from .model_discovery import _weights_missing

            if _weights_missing(subdir):
                continue  # a config-only download: not a model until its weights arrive

            model_id = subdir.name
            alias_type = None
            if model_id.startswith(".ollama--") and subdir.is_symlink():
                from urllib.parse import unquote

                model_id = unquote(model_id.removeprefix(".ollama--"))
                alias_type = _detect_model_type(str(subdir.resolve()))

            # Skip if already registered and loaded/loading.
            # Loading entries must not be overwritten — would orphan loading events.
            existing = self._entries.get(model_id)
            if existing is not None and (existing.is_loaded or existing.is_loading):
                continue

            # Preserve pinned status from existing registration
            was_pinned = existing.is_pinned if existing is not None else False

            try:
                raw_bytes = sum(
                    f.stat().st_size
                    for f in subdir.rglob("*.safetensors")
                    if f.is_file()
                )
            except (OSError, PermissionError) as e:
                logger.warning("Skipping model %s: cannot read files: %s", model_id, e)
                continue
            estimated = int(raw_bytes * 1.8)

            self.register_model(
                model_id=model_id,
                model_path=str(subdir),
                estimated_bytes=estimated,
                pinned=was_pinned,
                **({"model_type": alias_type} if alias_type is not None else {}),
            )
            count += 1

        logger.info(f"Discovered {count} models in {models_dir}")
        return count

    def resolve_model_id(self, model_id: str) -> str | None:
        """Resolve a model ID with case-insensitive + prefix stripping fallback."""
        if replacement := self._replacement(model_id):
            return replacement
        if model_id in self._entries:
            return model_id

        lower = model_id.lower()
        for mid in self._entries:
            if mid.lower() == lower:
                return mid

        if "/" in model_id:
            stripped = model_id.rsplit("/", 1)[-1]
            if stripped in self._entries:
                return stripped
            for mid in self._entries:
                if mid.lower() == stripped.lower():
                    return mid

        return self._resolve_alias(model_id)

    def _current_name(self, model_id: str) -> str:
        """The name to load for one that was stored earlier (a pin, a reload after a pause, a setting)."""
        return self._replacement(model_id) or model_id

    def _replacement(self, model_id: str) -> str | None:
        """The registered folder that stands for a former packing's name, so that a saved setting keeps working."""
        from .model_offer import REPLACED, packed_by_yunshu

        new = REPLACED.get(model_id.rsplit("/", 1)[-1].lower())
        if new is None or new not in self._entries:
            return None
        old = next(
            (
                e
                for m, e in self._entries.items()
                if m.lower() == model_id.rsplit("/", 1)[-1].lower()
            ),
            None,
        )
        return None if old is not None and not packed_by_yunshu(old.model_path) else new

    def _resolve_alias(self, model_id: str) -> str | None:
        """``YUNSHU_MODEL_ALIASES``: agents ask for names like ``claude-sonnet-4-5``, ``opus`` or
        ``gpt-5``. ``{"claude-*": "qwen3.8-27b", "*": "qwen3.8-27b"}`` maps them onto a served model
        (exact names, ``prefix*`` patterns, and ``*`` for everything else; the first match wins)."""
        from . import settings

        aliases = settings.get("YUNSHU_MODEL_ALIASES")
        if not isinstance(aliases, dict):
            return None
        lower = model_id.lower()
        for pattern, target in aliases.items():
            pat = str(pattern).lower()
            if (
                pat == "*"
                or pat == lower
                or (pat.endswith("*") and lower.startswith(pat[:-1]))
            ):
                for mid in self._entries:
                    if mid == target or mid.lower() == str(target).lower():
                        return mid
        return None

    @property
    def paused(self) -> dict | None:
        """The maintenance pause in force (a copy), or None while serving."""
        if self._paused is None or time.time() >= self._paused["until"]:
            return None
        return {**self._paused, "waiting": self.waiting_requests}

    async def pause_serving(
        self,
        reason: str,
        drain_timeout_s: float = 120.0,
        retry_after_s: int = 60,
        max_s: float = 4 * 3600.0,
        wait_s: float = 0.0,
    ) -> dict:
        """Pause serving without stopping the process: refuse every new load, let in-flight requests
        finish (up to ``drain_timeout_s``, then force), and unload every model so its memory goes back
        to the machine. The gateway stays up: /v1/models, /health, /metrics and the console keep
        answering, inference gets 503 + Retry-After. ``resume_serving`` reloads what was loaded.

        With ``wait_s`` a request that comes in is held for up to that long and answered once serving is back:
        whoever paused reads ``paused["waiting"]`` and ends the pause.

        The pause ends by itself after ``max_s``, so a caller that dies cannot leave serving off; calling
        again while paused renews it."""
        if self.paused is not None:
            assert self._paused is not None
            self._paused["until"] = time.time() + max_s
            self._save_pause()
            return {"paused": self.paused, "unloaded": [], "forced": False}
        # an expired pause the sweep has not ended yet is a new pause that still owes its reloads
        owed = self._paused["reload"] if self._paused is not None else []
        reload = list(
            dict.fromkeys(
                [
                    *owed,
                    *(
                        m
                        for m, e in self._entries.items()
                        if e.is_loaded or e.is_loading
                    ),
                ]
            )
        )
        self._paused = {
            "reason": reason,
            "since": time.time(),
            "until": time.time() + max_s,
            "retry_after_s": int(retry_after_s),
            "wait_s": float(wait_s),
            "reload": reload,
        }
        self._save_pause()
        notify_state_change()
        logger.info("Serving paused (%s): draining %s", reason, reload)
        deadline = time.monotonic() + drain_timeout_s

        def busy() -> list[str]:
            return [
                m
                for m, e in self._entries.items()
                if e.is_loading
                or (e.is_loaded and (self._held(e) or idle_state(e.engine) == "active"))
            ]

        while busy() and time.monotonic() < deadline:
            await asyncio.sleep(0.25)
        left = busy()
        forced = bool(left)
        if forced:
            logger.warning("Serving pause: drain timed out, forcing unload of %s", left)
        unloaded = []
        for m in [m for m, e in self._entries.items() if e.is_loaded]:
            if await self.unload_model(
                m, force=forced or idle_state(self._entries[m].engine) == "unknown"
            ):
                unloaded.append(m)
        return {"paused": self.paused, "unloaded": unloaded, "forced": forced}

    def resume_serving(self) -> list[str]:
        """End the pause; returns the models that were loaded when it began (the caller reloads them)."""
        if self._paused is None:
            return []
        reload = list(self._paused.get("reload") or [])
        self._paused = None
        self._save_pause()
        notify_state_change()
        logger.info("Serving resumed; reloading %s", reload)
        return reload

    async def shutdown(self) -> None:
        """Gracefully unload all loaded models.

        Also signals any in-progress loading events so waiters don't hang.
        Idempotent: safe to call multiple times.
        """
        # No new load starts from here, whether or not a model is resident yet
        self._shutting_down = True
        for load in self._loads.values():
            load.given_up.set()
        self._ledger.unload_idle_models = lambda missing, least: None
        # Signal all loading events so any waiters unblock (the loader's own finally pops its event)
        for _model_id, event in list(self._loading_events.items()):
            event.set()

        # If no models are loaded, shutdown is a no-op
        if not any(e.is_loaded for e in self._entries.values()):
            return

        # Collect loaded model IDs under the lock, then unload each
        async with self._lock:
            loaded_ids = [mid for mid, e in self._entries.items() if e.is_loaded]

        for model_id in loaded_ids:
            try:
                # shutdown must tear down even models with active
                # requests (the process is going away regardless).
                await self.unload_model(model_id, force=True)
            except Exception as e:
                logger.error(
                    f"Error unloading {model_id} during shutdown: {e}", exc_info=True
                )

        logger.info(
            "ModelManager shutdown complete: %d models registered, %d loaded",
            len(self._entries),
            sum(1 for e in self._entries.values() if e.is_loaded),
        )

    def get_status(self) -> dict:
        """Return detailed pool status."""
        return {
            "max_memory_gb": (self.max_memory_bytes or 0) / (1 << 30),
            "max_memory_bytes": int(self.max_memory_bytes or 0),
            "current_memory_gb": self.used_bytes() / (1 << 30),
            "current_memory_bytes": int(self.used_bytes()),
            "models_registered": len(self._entries),
            "models_loaded": sum(1 for e in self._entries.values() if e.is_loaded),
            "eviction_stats": dict(self._eviction_stats),
            "memory_pressure_threshold": self.memory_pressure_threshold,
            "models": [
                {
                    "id": e.model_id,
                    "type": e.model_type.name,
                    "loaded": e.is_loaded,
                    "loading": e.is_loading,
                    "pinned": e.is_pinned,
                    "size_gb": round(e.estimated_bytes / (1 << 30), 2),
                    "size_bytes": int(e.estimated_bytes),
                    "last_access": e.last_access if e.last_access > 0 else None,
                    "error": e.load_error,
                }
                for e in sorted(self._entries.values(), key=lambda x: x.model_id)
            ],
        }
