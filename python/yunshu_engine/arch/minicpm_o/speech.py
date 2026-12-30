"""The voice of MiniCPM-o 5.5: the words of an answer and what the text model thought at each of them become speech tokens
(25 a second), and those become sound.

Two parts. ``SpeechHead`` is the release's ``tts.*``: a 20-layer llama whose prompt is, for every spoken token, its own
embedding plus the text model's last hidden state, projected and set to length one. It is mlx-vlm's ``MiniCPMTTS`` with this
release's layout; the speaker channel is switched off in the checkpoint, the voice comes from the sample the decoder is given.
``Voice`` turns the tokens into sound with StepAudio2's flow model and vocoder (mlx-audio), from the release's own weights.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache
from mlx_vlm.models.minicpmo.config import MiniCPMTTSConfig
from mlx_vlm.models.minicpmo.tts import (
    MiniCPMTTS,
    TTSSamplingParams,
    sanitize_tts_weights,
)

SPOKEN_FROM, SPOKEN_TO = "<|tts_bos|>", "<|tts_eos|>"


def head_config(raw: dict[str, Any]) -> MiniCPMTTSConfig:
    """The release's ``tts_config`` in mlx-vlm's words; what this code does not do is refused by name."""
    if raw.get("condition_type") != "tokens_and_hidden_merge":
        raise ValueError(f"speech condition {raw.get('condition_type')!r}")
    if raw.get("normalize_projected_hidden_type", "l2_norm") != "l2_norm":
        raise ValueError(
            f"speech normalisation {raw['normalize_projected_hidden_type']!r}"
        )
    if raw.get("num_spk_embs") and not raw.get("disable_spk_emb"):
        raise ValueError("speech with a speaker embedding")
    known = {f.name for f in fields(MiniCPMTTSConfig)}
    return MiniCPMTTSConfig(
        **{k: v for k, v in raw.items() if k in known}
        | {"condition_type": "hidden_text_merge"}
    )


def sound_budget(words: int) -> int:
    """Speech tokens a piece of ``words`` text tokens may take (the release's bound: about 16 a word are used, and a head
    that misses its end would otherwise repeat a syllable for twenty seconds)."""
    return min(500, max(75, 30 * words))


@dataclass
class ReplyState:
    """What the voice has said in this reply: each piece goes on from it."""

    cache: list[KVCache]
    said: list[int] = field(default_factory=list)


class SpeechHead(nn.Module):
    """Speech tokens from the spoken part of an answer."""

    def __init__(self, raw: dict[str, Any]):
        super().__init__()
        self.tts = MiniCPMTTS(head_config(raw))

    @classmethod
    def load(cls, checkpoint: Path, raw: dict[str, Any]) -> SpeechHead:
        weights: dict[str, mx.array] = {}
        index = checkpoint / "model.safetensors.index.json"
        if index.is_file():
            files = sorted(
                {
                    checkpoint / name
                    for key, name in json.loads(index.read_text())["weight_map"].items()
                    if key.startswith("tts.")
                }
            )
        else:
            files = sorted(checkpoint.glob("*.safetensors"))
        for f in files:
            shard = mx.load(str(f))
            if not isinstance(shard, dict):
                raise ValueError(
                    f"{f.name}: speech weights must be a tensor dictionary"
                )
            weights |= {k: v for k, v in shard.items() if k.startswith("tts.")}
        if not weights:
            raise ValueError(f"{checkpoint.name}: no speech weights (tts.*)")
        head = cls(raw)
        weights = {
            k: v
            for k, v in sanitize_tts_weights(weights).items()
            # the layer norms belong to the other normalisation, the backbone never embeds a token itself
            if not k.startswith(
                (
                    "tts.projector_semantic_norm.",
                    "tts.projector_spk_norm.",
                    "tts.model.embed_tokens.",
                )
            )
        }
        head.tts.model.embed_tokens = nn.Identity()
        head.load_weights(list(weights.items()))
        mx.eval(head.parameters())
        return head

    def condition(
        self, tokens: mx.array, hidden: mx.array | None, last: bool = True
    ) -> mx.array:
        """``[1, n, width]`` for ``n`` spoken tokens and their hidden states (none: only the closing marks); ``last``
        says the reply ends with them, and is said once in a reply."""
        tts = self.tts
        parts = []
        if hidden is not None:
            thought = tts.projector_semantic(hidden).astype(mx.float32)
            thought = thought / mx.maximum(
                mx.linalg.norm(thought, axis=-1, keepdims=True), 1e-12
            )
            words = tts.emb_text(tokens)
            parts.append(words + thought.astype(words.dtype))
        ends = [tts.config.text_eos_token_id] if last else []
        parts.append(tts.emb_text(mx.array([*ends, tts.audio_bos_token_id])))
        return mx.concatenate(parts)[None]

    def reply(self) -> ReplyState:
        return ReplyState([KVCache() for _ in self.tts.model.layers])

    def room(self, state: ReplyState, words: int) -> bool:
        """Whether the voice can still place a piece of ``words`` tokens after what it has said."""
        need = words + 2 + sound_budget(words)
        return bool(
            state.cache[0].offset + need <= self.tts.config.max_position_embeddings
        )

    def tokens(
        self,
        condition: mx.array,
        sampling: TTSSamplingParams | None = None,
        limit: int = 2048,
        state: ReplyState | None = None,
    ) -> Iterator[int]:
        """Speech tokens one by one until the head says this piece is done; ``state`` is what the reply said before."""
        tts = self.tts
        how = sampling or TTSSamplingParams()
        stop = tts.config.num_audio_tokens - 1
        state = state or self.reply()
        x = condition
        for _ in range(limit):
            h = tts.model(
                mx.zeros(x.shape[:2], mx.int32), cache=state.cache, input_embeddings=x
            )
            logits = tts.head_code[0](h[:, -1]).astype(mx.float32)
            logits = tts._apply_repetition_penalty(
                logits, state.said, how.repetition_penalty, how.repetition_context_size
            )
            token = int(tts._sample(logits, how).item())
            if token == stop:
                return
            state.said.append(token)
            yield token
            x = tts.emb_code[0](mx.array([[token]]))


@dataclass
class Sample:
    """The recording whose voice is spoken with, prepared once."""

    prompt: dict[str, mx.array]


class Voice:
    """Speech tokens to 24 kHz sound."""

    sample_rate = 24000

    def __init__(self, folder: Path):
        from mlx_audio.codec.models.stepaudio2 import StepAudio2Token2Wav

        self.codec = StepAudio2Token2Wav.from_pretrained(str(folder))

    def sample(self, recording: str | mx.array) -> Sample:
        return Sample(self.codec.prepare_prompt(recording))

    def whole(self, tokens: list[int], sample: Sample, steps: int = 10) -> mx.array:
        """One finished answer."""
        wav: mx.array = self.codec.decode(
            mx.array([tokens], mx.int32), sample.prompt, n_timesteps=steps
        )
        return wav.reshape(-1).astype(mx.float32)
