"""Text and audio inputs of the Fish Thinker: each ``<|audio_pad|>`` of the rendered chat becomes one slot per
audio token of its clip.

The checkpoint ships the frontend geometry but no normalisation values; they are the fixed floor and affine
scale of the sibling turn detector's ``mel_calibration.json`` (same encoder family, causal front end).
"""

from __future__ import annotations

import numpy as np

from ...turn_detect.audio_mel import MelCalibration, log_mel
from .audio_layout import SAMPLE_RATE, audio_token_count, padded_samples

CALIBRATION = MelCalibration(floor=-6.558402478694916)
AUDIO_TOKEN = "<|audio_pad|>"


class _Features:
    sampling_rate = SAMPLE_RATE

    def to_dict(self) -> dict:
        """What turns samples into features: part of the prefix cache's key."""
        return {
            "sampling_rate": SAMPLE_RATE,
            "floor": CALIBRATION.floor,
            "offset": CALIBRATION.norm_offset,
            "scale": CALIBRATION.norm_scale,
        }


def expand_audio(text: str, counts: list[int]) -> str:
    """``text`` with its n-th audio placeholder repeated ``counts[n]`` times; the numbers must match."""
    parts = text.split(AUDIO_TOKEN)
    if len(parts) - 1 != len(counts):
        raise ValueError(
            f"{len(parts) - 1} audio placeholders for {len(counts)} audio clips"
        )
    out = parts[0]
    for count, part in zip(counts, parts[1:], strict=True):
        out += AUDIO_TOKEN * count + part
    return out


def clip_features(clips: list) -> tuple[np.ndarray, np.ndarray]:
    """``(input_features [clips, 128, frames], feature_attention_mask [clips, frames])`` of 16 kHz clips."""
    mels = []
    for clip in clips:
        pcm = np.asarray(clip, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            raise ValueError("an audio clip holds no samples")
        pcm = np.pad(pcm, (0, padded_samples(pcm.size) - pcm.size))
        mels.append(log_mel(pcm, CALIBRATION))
    frames = max(m.shape[1] for m in mels)
    features = np.zeros((len(mels), 128, frames), dtype=np.float32)
    mask = np.zeros((len(mels), frames), dtype=np.int32)
    for i, mel in enumerate(mels):
        features[i, :, : mel.shape[1]] = mel
        mask[i, : mel.shape[1]] = 1
    return features, mask


class FishThinkerProcessor:
    supports_multiple_audio = True

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.feature_extractor = _Features()

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(path, **kwargs))

    def audio_tokens(self, samples: int) -> int:
        return audio_token_count(samples)

    def to_dict(self) -> dict:
        return dict(self.feature_extractor.to_dict())

    @property
    def chat_template(self):
        return self.tokenizer.chat_template

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def __call__(
        self,
        text=None,
        images=None,
        audio=None,
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        return_tensors="mlx",
    ):
        if images:
            raise ValueError("this model takes audio and text, not images")
        texts = [text] if isinstance(text, str) else list(text)
        features = {}
        if audio is not None and len(audio):
            if len(texts) != 1:
                raise ValueError("audio prompts are processed one at a time")
            clips = audio if isinstance(audio, list) else [audio]
            counts = [audio_token_count(np.asarray(c).size) for c in clips]
            texts = [expand_audio(texts[0], counts)]
            mels, mask = clip_features(clips)
            features = {"input_features": mels, "feature_attention_mask": mask}
        encoded = self.tokenizer(
            texts,
            padding=padding,
            padding_side=padding_side,
            add_special_tokens=add_special_tokens,
        )
        out = {
            "input_ids": np.asarray(encoded["input_ids"], dtype=np.int32),
            "attention_mask": np.asarray(encoded["attention_mask"], dtype=np.int32),
            **features,
        }
        if return_tensors == "mlx":
            import mlx.core as mx

            return {k: mx.array(v) for k, v in out.items()}
        return out
