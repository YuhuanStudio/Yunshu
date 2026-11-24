from __future__ import annotations

"""Shared engine types.

EngineConfig and RequestPhase are used by multiple engine modules
(engine, tts_engine, asr_engine, image_engine, model_manager).
"""

from dataclasses import dataclass
from enum import Enum, auto


class RequestPhase(Enum):
    WAITING = auto()
    PREFILLING = auto()
    DECODING = auto()
    FINISHED = auto()


@dataclass
class EngineConfig:
    """Engine tuning parameters.

    Per-engine knobs read by the round driver and the model manager (prefill chunking, cache cleanup cadence).
    """

    prefill_batch_size: int = 8
    prefill_step_size: int = 2048
    max_kv_size: int | None = None
    step_interval_ms: float = 1.0
    deferred_clear_delay: int = 8
    cache_cleanup_interval: int = 512
