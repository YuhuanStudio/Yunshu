"""Single-session streaming ATD coordinator; called on the MLX thread."""

from dataclasses import dataclass
from typing import Any, cast

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .audio_mel import MelCalibration
from .backbone import TurnBackbone
from .chunks import ChunkWindows
from .decode_chain import (
    EV_TURN_END,
    TURN_TOKEN_ORDER,
    VOICE_TOKENS,
    SessionResetPolicy,
    TurnStateMachine,
    TwoChunkAggregator,
)
from .loader import AtdWeights


@dataclass(frozen=True)
class TurnChunk:
    chunk: int
    raw: str
    aggregated: str
    decoded: str
    logits: tuple[float, ...]
    reset_reason: str | None
    rule: str | None = None


class TurnDetector:
    def __init__(
        self,
        weights: AtdWeights,
        metadata: dict,
        calibration: MelCalibration,
        *,
        preroll_chunks: int | None = None,
        soft_limit: int = 906,
        hard_limit: int = 2000,
    ):
        config = metadata["source_config"]
        self.weights = weights
        self.backbone = TurnBackbone(
            weights.language_model, config, metadata["token_ids"]
        )
        self.windows = ChunkWindows(
            calibration,
            config["turn_detection"].get("preroll_chunks", 4)
            if preroll_chunks is None
            else preroll_chunks,
        )
        self.aggregator = TwoChunkAggregator()
        self.state = TurnStateMachine()
        self.reset_policy = SessionResetPolicy(
            soft_limit=soft_limit, hard_limit=hard_limit
        )
        self.no_onset = 0
        self.chunk = 0
        self._id_by_name = dict(
            zip(
                config["turn_detection"]["turn_token_names"],
                config["turn_detection"]["turn_token_ids"],
                strict=True,
            )
        )

    def state_bytes(self) -> int:
        """What this session's attention and GDN caches hold."""
        held = 0
        for cache in self.backbone.cache:
            # mlx types tree_flatten as a list or a dict; here it is (path, array) pairs
            leaves = cast("list[tuple[str, Any]]", tree_flatten(cache.state))
            held += sum(int(getattr(leaf, "nbytes", 0)) for _, leaf in leaves)
        return held

    def append(self, samples: np.ndarray, playing: bool) -> list[TurnChunk]:
        result = []
        for window in self.windows.append(samples):
            features = self.weights.audio_encoder(mx.array(window.mel))[:, 35:39]
            logits = self.backbone.step(
                features, playing if not window.preroll else False
            )
            probs = mx.softmax(logits.astype(mx.float32))
            mx.eval(logits, probs)
            values = tuple(float(value) for value in np.asarray(logits))
            probabilities = np.asarray(probs).tolist()
            raw = TURN_TOKEN_ORDER[int(np.argmax(values))]
            if window.preroll:
                self.reset_policy.ctx_chunks += 1
                continue
            aggregated, _ = self.aggregator.step(raw, probabilities)
            decoded, rule = self.state.step(aggregated)
            self.no_onset = (
                0
                if decoded in VOICE_TOKENS or decoded == EV_TURN_END
                else self.no_onset + 1
            )
            due = self.reset_policy.check_after_chunk(
                raw, not self.state.turn, self.no_onset
            )
            if due:
                self.backbone.reset(self._id_by_name[due.prefix])
                self.windows.reset_context()
                self.reset_policy.reset(due.prefix)
                if not self.state.turn:
                    self.aggregator.reset()
                    self.state.reset()
            result.append(
                TurnChunk(
                    self.chunk,
                    raw,
                    aggregated,
                    decoded,
                    values,
                    due.reason if due else None,
                    rule,
                )
            )
            self.chunk += 1
        return result
