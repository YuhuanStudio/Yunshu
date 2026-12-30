"""Pictures, videos and sounds of a MiniCPM-o 5.5 prompt: MiniCPM-V 4.7's processor plus the Whisper mel of the clips.

The release writes ``<unk>`` into picture slots and sound slots alike; here they are ``<|image_pad|>`` / ``<|video_pad|>`` /
``<|audio_pad|>``, so the prefix cache and the positions can tell them apart. The model never sees these ids: every slot's
embedding is replaced.
"""

from __future__ import annotations

import numpy as np
from mlx_vlm.models.minicpmv4_7.processing_minicpmv4_7 import MiniCPMV4_7Processor

from .audio_layout import (
    HOP,
    MIN_SAMPLES,
    PIECE_FRAMES,
    SAMPLE_RATE,
    audio_token_count,
)

AUDIO_MARK = "<audio>./</audio>"
AUDIO_TOKEN = "<|audio_pad|>"


class _Features:
    sampling_rate = SAMPLE_RATE
    mels = 80

    def __init__(self):
        self._whisper = None

    def to_dict(self) -> dict:
        """What turns samples into features: part of the prefix cache's key."""
        return {"sampling_rate": SAMPLE_RATE, "mels": self.mels, "norm": "whisper-30s"}

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        """``[80, frames]``: each 30 s piece is padded, scaled by its own loudest value and cut back to its length."""
        if self._whisper is None:
            from transformers import WhisperFeatureExtractor

            self._whisper = WhisperFeatureExtractor(feature_size=self.mels)
        size, out = PIECE_FRAMES * HOP, []
        for at in range(0, len(clip), size):
            piece = clip[at : at + size]
            mel = self._whisper(
                piece,
                sampling_rate=SAMPLE_RATE,
                padding="max_length",
                return_tensors="np",
            )["input_features"][0]
            out.append(mel[:, : -(-len(piece) // HOP)])
        return np.concatenate(out, axis=1)


def expand_audio(text: str, counts: list[int]) -> str:
    """``text`` with its n-th sound mark turned into ``counts[n]`` slots; the numbers must match."""
    parts = text.split(AUDIO_MARK)
    if len(parts) - 1 != len(counts):
        raise ValueError(
            f"{len(parts) - 1} audio placeholders for {len(counts)} audio clips"
        )
    out = parts[0]
    for count, part in zip(counts, parts[1:], strict=True):
        out += "<|audio_start|>" + AUDIO_TOKEN * count + "<|audio_end|>" + part
    return out


class MiniCPMO55Processor(MiniCPMV4_7Processor):
    model_type = "minicpmo5_5"
    supports_multiple_audio = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feature_extractor = _Features()

    def audio_tokens(self, samples: int) -> int:
        return audio_token_count(samples)

    def clip_features(self, clips: list) -> tuple[np.ndarray, np.ndarray]:
        """``(input_features [clips, 80, frames], feature_attention_mask [clips, frames])`` of 16 kHz clips."""
        mels = []
        for clip in clips:
            pcm = np.asarray(clip, dtype=np.float32).reshape(-1)
            if pcm.size == 0:
                raise ValueError("an audio clip holds no samples")
            pcm = np.pad(pcm, (0, max(0, MIN_SAMPLES - pcm.size)))
            mels.append(self.feature_extractor(pcm))
        frames = max(m.shape[1] for m in mels)
        features = np.zeros((len(mels), mels[0].shape[0], frames), dtype=np.float32)
        mask = np.zeros((len(mels), frames), dtype=np.int32)
        for i, mel in enumerate(mels):
            features[i, :, : mel.shape[1]] = mel
            mask[i, : mel.shape[1]] = 1
        return features, mask

    def __call__(self, text=None, images=None, videos=None, audio=None, **kwargs):
        texts = [text] if isinstance(text, str) else list(text or [""])
        # the template's parentheses around a picture are prompt sugar, not text
        texts = [t.replace("(<image>./</image>)", "<image>./</image>") for t in texts]
        clips = kwargs.pop("audios", None) if audio is None else audio
        features = {}
        if clips is not None and len(clips):
            if len(texts) != 1:
                raise ValueError("audio prompts are processed one at a time")
            clips = list(clips) if isinstance(clips, (list, tuple)) else [clips]
            counts = [audio_token_count(np.asarray(c).size) for c in clips]
            texts = [expand_audio(texts[0], counts)]
            mels, mask = self.clip_features(clips)
            features = {"input_features": mels, "feature_attention_mask": mask}
        out = super().__call__(text=texts, images=images, videos=videos, **kwargs)
        if features and kwargs.get("return_tensors", "mlx") == "mlx":
            import mlx.core as mx

            features = {k: mx.array(v) for k, v in features.items()}
        return {**out, **features}
