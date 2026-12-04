"""Optional neural VAD (Silero via mlx-audio) for realtime turn detection."""

from __future__ import annotations

import logging
from typing import cast

from yunshu_engine import settings

logger = logging.getLogger(__name__)


# ── Optional neural VAD (Silero via mlx-audio) ──────────────────────────────
# Default turn detection is the energy-RMS heuristic in _run_vad (zero deps). Set
# YUNSHU_REALTIME_VAD=silero to use Silero instead: far fewer false triggers, and
# it makes the OpenAI `threshold` config a real speech-probability (the RMS path
# has to fudge it as threshold*0.05). Lazy-loaded once, shared across sessions.
SILERO_VAD_RATE = 16000  # we resample input to 16 kHz for Silero


_silero_vad = None  # the loaded model (or False if load failed)


_SILERO_REPO = "mlx-community/silero-vad"


def _silero_vad_enabled() -> bool:
    return cast(bool, settings.get("YUNSHU_REALTIME_VAD") == "silero")


def _get_silero_vad():
    """Lazy-load the Silero VAD model. Returns the model, or None if disabled or
    the load fails (caller falls back to the energy heuristic)."""
    global _silero_vad
    if _silero_vad is None:
        if not _silero_vad_enabled():
            return None
        try:
            from yunshu_engine.vad import load_silero

            _silero_vad = load_silero(settings.get("YUNSHU_REALTIME_VAD_MODEL"))
            logger.info("Realtime VAD: Silero loaded (%s).", _SILERO_REPO)
        except Exception:
            logger.warning(
                "Silero VAD load failed — falling back to energy VAD", exc_info=True
            )
            _silero_vad = False  # sentinel: don't retry every chunk
    return _silero_vad or None
