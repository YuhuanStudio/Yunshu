"""OCR Engine — Optical Character Recognition for image-to-text extraction.

Supports GLM-OCR and compatible models via mlx-vlm.
"""

import asyncio
import contextlib
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_TASK_PROMPTS = {
    "text": "Text Recognition:",
    "formula": "Formula Recognition:",
    "table": "Table Recognition:",
    # Case-insensitive accepted forms (per GLM-OCR model card)
    "text recognition": "Text Recognition:",
    "formula recognition": "Formula Recognition:",
    "table recognition": "Table Recognition:",
    "ocr": "Text Recognition:",
    "plain text": "Text Recognition:",
}


def _resolve_task_prompt(task: str | None) -> str:
    if not task:
        return _TASK_PROMPTS["text"]
    return _TASK_PROMPTS.get(task.lower().strip(), _TASK_PROMPTS["text"])


from .active_tracking import tracks_active
from .modality_engine import ModalityEngine

_LEADING_THINK = re.compile(r"\A\s*<think>.*?(?:</think>|\Z)", re.DOTALL)


def page_text(text: str) -> str:
    """The page's text without a leading reasoning block (also one cut off by the token cap): a thinking model must
    not answer OCR with its thoughts."""
    return _LEADING_THINK.sub("", text).strip()


class OCREngine(ModalityEngine):
    """OCR engine using GLM-OCR models via mlx-vlm.

    Owns an ``Engine`` for the same checkpoint and generates every OCR call
    through ``Engine.generate`` (the round driver). The OCR-specific pieces
    stay here: task-prompt resolution, the language hint, the GLM-OCR processor
    import, and the image-token estimate.
    """

    modality = "ocr"

    needs_kv = True  # decodes through an Engine (its KV; ResidentModel)

    def __init__(self, model_path: str, shared_vlm: Any = None) -> None:
        """``shared_vlm``: an already-loaded Engine for the same checkpoint (the
        model manager passes one when it serves that checkpoint as a VLM). The OCR
        engine then reuses it and never loads a second copy of the weights.

        ``YUNSHU_AUX_PLACEMENT=ocr=ane|cpu`` replaces the checkpoint by Apple Vision (a different, lossy-by-design OCR with no
        task prompts; see ``vision_ocr``); it needs macOS with swiftc and is refused with a typed reason otherwise."""
        from . import vision_ocr

        if vision_ocr.available():
            self.supported_devices = ("gpu", "ane", "cpu")
        super().__init__(model_path)
        self._vision: vision_ocr.VisionOcr | None = None
        self._shared_vlm = shared_vlm
        self._owns_vlm = False
        self._vlm: Any = None
        self._model = None  # the Engine's mlx-vlm model (config / vision_config reads)

    @property
    def is_loaded(self) -> bool:
        if self.placement.device != "gpu":
            return self._vision is not None
        return self._vlm is not None and self._vlm.is_loaded

    @staticmethod
    def _import_glm_ocr_processing() -> None:
        # Eagerly import GLM-OCR processing so its AutoProcessor patch is
        # installed before the VLM processor is resolved: without it GlmOcrProcessor
        # falls back to a plain TokenizersBackend with no image_processor, pixel_values
        # silently never reach the model and it emits an empty "```markdown```" wrapper.
        with contextlib.suppress(Exception):
            import mlx_vlm.models.glm_ocr.processing  # noqa: F401

    async def _load_async(self) -> None:
        """Load the checkpoint into an ``Engine`` (or reuse the shared one). A failed
        Engine start raises: the manager must not register a dead OCR engine."""
        if self.placement.device != "gpu":
            from .vision_ocr import VisionOcr

            self._vision = await asyncio.get_running_loop().run_in_executor(
                self._executor,
                lambda: VisionOcr(cpu_only=self.placement.device == "cpu"),
            )
            return
        from .engine import Engine

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._import_glm_ocr_processing)
        shared = self._shared_vlm
        if shared is not None and getattr(shared, "is_loaded", False):
            # the checkpoint is already resident in an Engine: reuse it (one copy of
            # the weights in memory). stop() then leaves it running for its owner.
            self._owns_vlm = False
            vlm = shared
        else:
            vlm = Engine(self._model_path)
            self._owns_vlm = True
            self._vlm = vlm  # a failed start is released through stop()
            await vlm.start()
        self._vlm = vlm
        self._model = vlm._model

    async def _release_async(self) -> None:
        vision, self._vision = self._vision, None
        if vision is not None:
            vision.close()
        vlm, self._vlm = self._vlm, None
        if vlm is not None and self._owns_vlm:
            await vlm.stop()
        self._owns_vlm = False
        self._model = None

    def _model_config(self) -> Any:
        """The loaded model's config: the mlx-vlm model object's config, else the
        config.json dict the Engine read."""
        cfg = getattr(self._model, "config", None)
        if cfg is None and self._vlm is not None:
            cfg = getattr(self._vlm, "_config", None)
        return cfg

    def _get_vision_config(self) -> dict[str, Any]:
        """Return the model's vision_config dict (or empty when missing)."""
        cfg = self._model_config()
        if cfg is None:
            return {}
        # mlx-vlm wraps config either as a dataclass-like object or a dict.
        vision_cfg = getattr(cfg, "vision_config", None)
        if vision_cfg is None and isinstance(cfg, dict):
            vision_cfg = cfg.get("vision_config")
        if vision_cfg is None:
            return {}
        # Some configs expose vision_config as a dataclass; coerce to a plain dict.
        if hasattr(vision_cfg, "__dict__") and not isinstance(vision_cfg, dict):
            try:
                return {
                    k: v
                    for k, v in vision_cfg.__dict__.items()
                    if not k.startswith("_")
                }
            except Exception:
                return {}
        return dict(vision_cfg) if isinstance(vision_cfg, dict) else {}

    def _estimate_image_tokens(self, image_path: str) -> int:
        """Estimate the number of vision tokens this image contributes to the
        prompt.

        Approximates ``(H/patch_size) * (W/patch_size) / (merge_size**2)``,
        returning 0 (unknown) when image dimensions or
        vision_config.patch_size cannot be resolved. This is used to make the returned
        ``prompt_tokens`` reflect the real model input cost rather than just
        the text portion (which would underreport by >90% for image inputs).
        """
        try:
            from PIL import Image

            with Image.open(image_path) as im:
                width, height = im.size
        except Exception:
            return 0

        vision_cfg = self._get_vision_config()
        patch_size = int(vision_cfg.get("patch_size") or 0)
        if patch_size <= 0:
            return 0  # unknown: report no image tokens rather than a guessed patch size
        merge_size = max(
            1, int(vision_cfg.get("spatial_merge_size") or 1)
        )  # absent = no spatial merge

        # Floor division mirrors how processors tile the image into patches.
        h_patches = max(1, height // patch_size)
        w_patches = max(1, width // patch_size)
        tokens = (h_patches * w_patches) // (merge_size * merge_size)
        return max(1, tokens)

    @staticmethod
    def _build_messages(
        image_path: str, task: str, language: str | None = None
    ) -> list[dict[str, Any]]:
        """Chat messages for one OCR call: the image, then the task prompt.

        The task prompt is the GLM-OCR card prompt for ``task`` (see
        ``_resolve_task_prompt``); a language hint is appended to it. Engine
        expands the image part through the model's own chat template.
        """
        task_prompt = _resolve_task_prompt(task)
        # honor the language hint on the primary engine path (it was
        # accepted then ignored — only the VLM-fallback in routers/ocr.py applied
        # it, so the same endpoint behaved differently per engine).
        if language:
            task_prompt = f"{task_prompt}\n\nRespond in {language}."
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"file://{image_path}"}},
                    {"type": "text", "text": task_prompt},
                ],
            }
        ]

    @tracks_active
    async def extract_text(
        self,
        image_path: str,
        language: str | None = None,
        task: str = "text",
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        """Extract text from an image file.

        Generation runs through ``Engine.generate`` (the round driver), greedy
        with the 4096-token cap the native OCR path always used. ``cancel_event``
        is forwarded so a client disconnect stops the decode between steps.

        Args:
            image_path: Path to the image file (must live under YUNSHU_MEDIA_DIR)
            language: Optional language hint
            task: OCR task type — "text", "formula", or "table"
            cancel_event: optional threading.Event set on client disconnect

        Returns:
            {"text": "...", "confidence": None, "language": str|None, ...}
        """
        if not self.is_loaded:
            raise RuntimeError("OCR engine not started")
        if self._vision is not None:
            return await self._extract_vision(image_path, language, task)

        messages = self._build_messages(image_path, task, language)
        assert self._vlm is not None  # is_loaded checked it
        result = await self._vlm.generate(
            messages=messages,
            max_tokens=4096,
            temperature=0.0,
            top_p=1.0,
            # the old native path never enabled reasoning; keep it off explicitly
            enable_thinking=False,
            cancel_event=cancel_event,
        )
        prompt_tokens = int(result.get("prompt_tokens", 0) or 0)
        completion_tokens = int(result.get("completion_tokens", 0) or 0)
        image_tokens = self._estimate_image_tokens(image_path)
        out = {
            "text": page_text(result.get("text", "") or ""),
            "finish_reason": result.get("finish_reason"),
            # (honesty): the VLM-OCR model emits no confidence score, so
            # the old hardcoded 1.0 was a fabricated "measurement". Report None —
            # confidence is genuinely unknown, not perfect.
            "confidence": None,
            "language": None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "image_tokens": int(image_tokens),
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if language:
            out["language"] = language
        return out

    async def _extract_vision(
        self, image_path: str, language: str | None, task: str
    ) -> dict[str, Any]:
        if task != "text":
            raise ValueError(
                f"Apple Vision OCR only reads plain text, not task {task!r}; use the GPU placement"
            )
        vision = self._vision
        assert vision is not None
        loop = asyncio.get_running_loop()
        ms, text = await loop.run_in_executor(
            self._executor, vision.recognize, image_path, language
        )
        return {
            "text": text,
            "confidence": None,
            "language": language,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "image_tokens": 0,
            "total_tokens": 0,
            "backend": "apple-vision",
            "recognize_ms": round(ms, 1),
        }

    def get_stats(self) -> dict:
        return {
            "model": self._model_path,
            "loaded": self.is_loaded,
            "running": self._running,
        }
