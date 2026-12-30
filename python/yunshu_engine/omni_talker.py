"""Qwen3-Omni back end after the Thinker: Talker + code2wav, fed from a Thinker that ran as a round-driver row.

``mlx_vlm`` ``qwen3_omni_moe.generate_stream`` runs its own Thinker loop, then builds the Talker prompt from the
Thinker's hidden states and token embeddings. This module is the second half of that function, taking the Thinker's
result as plain inputs (prompt ids, all ids, the accept-layer rows at the prompt's multimodal positions) so the
Thinker can be a driver row (``round_driver`` generic layer + ``SpeechTap``). The model's own ``_get_talker_*``
builders do the work, so the Talker input equals what ``generate_stream`` builds.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


import mlx.core as mx
import numpy as np

from .round_driver.speech_tap import SpeechTap
from .omni_speaker import WAIT_FOR_TEXT, _OMNI_SPEAKERS, _prepare_inputs


def multimodal_positions(model: Any, ids: list[int]) -> list[int]:
    """Prompt positions holding audio / image / video placeholder tokens (the ones the Talker reads hidden rows at)."""
    tc = model.config.thinker_config
    mm = {tc.audio_token_id, tc.image_token_id, tc.video_token_id}
    return [i for i, t in enumerate(ids) if t in mm]


def speech_tap_for(model: Any, ids: list[int]) -> SpeechTap:
    """The tap a Thinker row needs: the Talker's accept layer (output index = layer + 1) at the multimodal positions."""
    layer = model.config.talker_config.accept_hidden_layer + 1
    return SpeechTap(layer, multimodal_positions(model, ids))


def thinker_ids(
    generated: list[int], max_new: int, eos: int, stops: set[int]
) -> list[int]:
    """Generated ids as ``generate_stream`` reports them: a turn that ended on its end token keeps that token.

    The driver may drop the stop token it ended on; a run shorter than the budget ended on one."""
    out = list(generated)
    if out and out[-1] in stops:
        out[-1] = eos
    elif len(out) < max_new:
        out.append(eos)
    return out


def scatter_hidden(
    rows: mx.array, positions: list[int], total: int, dtype: Any
) -> mx.array:
    """[1, total, D] hidden states: the tap rows at ``positions``, zeros elsewhere (the Talker reads only those)."""
    dim = int(rows.shape[-1]) if rows.size else 1
    full = mx.zeros((total, dim), dtype=dtype)
    if positions:
        full[mx.array(positions)] = rows.astype(dtype)
    return full[None]


def talker_audio_stream(
    model: Any,
    prompt_ids: mx.array,
    sequences: mx.array,
    hidden_all: mx.array,
    embed_all: mx.array,
    *,
    speaker: str,
    talker_max_new_tokens: int,
    talker_temperature: float,
    talker_top_p: float = 1.0,
    chunk_size: int = 300,
    left_context_size: int = 25,
    per_frame: bool = False,
) -> Iterator[mx.array | None]:
    """Yield float32 wav chunks. ``prompt_ids`` [1, P]; ``sequences`` [1, T] prompt + generated ids.
    ``per_frame``: also yield ``None`` after each codec frame that completed no chunk, so a caller that
    runs one ``next`` per MLX-executor task holds the GPU thread for one Talker step, not one chunk."""
    cfg = model.config
    speaker_id = cfg.talker_config.speaker_id.get(speaker.lower())
    if speaker_id is None:
        raise NotImplementedError(f"Speaker {speaker} not implemented")
    im_start = np.where(np.array(prompt_ids[0] == cfg.im_start_token_id))[0].tolist()
    bounds = im_start + [int(sequences.shape[-1])]
    tc = cfg.thinker_config
    mm_mask = (
        (sequences == tc.audio_token_id)
        | (sequences == tc.image_token_id)
        | (sequences == tc.video_token_id)
    )
    special = mx.array(
        [[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]],
        dtype=prompt_ids.dtype,
    )
    proj = model.talker.text_projection(
        model.thinker.language_model.model.embed_tokens(special)
    )
    tts_bos, tts_eos, tts_pad = proj[:, 0:1], proj[:, 1:2], proj[:, 2:3]
    embeds, tids = [], []
    trailing = None
    for i in range(len(bounds) - 1):
        start, end = bounds[i], bounds[i + 1]
        role = int(prompt_ids[0, start + 1])
        if role == cfg.system_token_id:
            continue
        if role == cfg.user_token_id:
            embeds.append(
                model._get_talker_user_parts(start, end, mm_mask, hidden_all, embed_all)
            )
            tids.append(sequences[:, start:end])
        elif role == cfg.assistant_token_id and i == len(bounds) - 2:
            a_emb, a_ids, trailing = model._get_talker_assistant_parts(
                start, end, speaker_id, embed_all, tts_pad, tts_bos, tts_eos
            )
            embeds.append(a_emb)
            tids.append(a_ids)
    if not embeds:
        return
    codes: list[Any] = []
    decoded = 0
    for residual in model.talker.generate_stream(
        inputs_embeds=mx.concatenate(embeds, axis=1),
        trailing_text_hidden=trailing,
        tts_pad_embed=tts_pad,
        talker_input_ids=mx.concatenate(tids, axis=1),
        max_new_tokens=talker_max_new_tokens,
        temperature=talker_temperature,
        top_p=talker_top_p,
    ):
        codes.append(residual)
        if len(codes) >= chunk_size:
            buf = mx.stack(codes, axis=1).transpose(0, 2, 1)
            wav, decoded = model.code2wav.stream_decode(
                buf, chunk_size, left_context_size, decoded
            )
            if wav is not None:
                mx.eval(wav)
                yield wav.astype(mx.float32)
                continue
        if per_frame:
            yield None
    if codes:
        buf = mx.stack(codes, axis=1).transpose(0, 2, 1)
        wav = model.code2wav.flush_decode(buf, left_context_size, decoded)
        if wav is not None:
            mx.eval(wav)
            yield wav.astype(mx.float32)


class TalkerSpeaker:
    """The native Talker behind the shared spoken-answer interface."""

    sample_rate = 24000
    allow_draft = False

    def __init__(self, model, processor, runner, checkpoint=None):
        self.model, self.processor, self.runner = model, processor, runner

    def voices(self):
        cfg = getattr(getattr(self.model, "config", None), "talker_config", None)
        return sorted(getattr(cfg, "speaker_id", None) or _OMNI_SPEAKERS)

    def turn(self, prepared, voice, *, limit, temperature, chunk_size):
        return TalkerTurn(self, prepared, voice, limit, temperature, chunk_size)

    def prepare(self, conv: list[dict], with_tap: bool = True):
        """On the MLX thread: the Thinker row's inputs (prompt ids, prompt kwargs, speech tap) for one turn."""
        from .mrope import clear_rope_state

        mi, _ = _prepare_inputs(self.processor, conv)
        input_ids = mi["input_ids"]
        ids = [int(t) for t in input_ids[0].tolist()]
        mm = {
            k: mi[k]
            for k in (
                "input_features",
                "feature_attention_mask",
                "audio_feature_lengths",
                "pixel_values",
                "pixel_values_videos",
                "image_grid_thw",
                "video_grid_thw",
            )
            if mi.get(k) is not None
        }
        tap = speech_tap_for(self.model, ids) if with_tap else None
        pkw = None
        if mm:
            if not self.runner.busy():
                clear_rope_state(self.model)
            embed = self.model.thinker.get_input_embeddings(input_ids, **mm)
            data = {
                k: v
                for k, v in mi.items()
                if k not in ("input_ids", "pixel_values", "attention_mask")
            }
            pkw = {
                **data,
                **{k: v for k, v in embed.to_dict().items() if v is not None},
            }
            mx.eval(list(pkw.values()))
        salt = None
        if mm:
            # Placeholder token ids do not identify what was heard or seen: every processor media input goes into
            # the APC namespace of this row (with the model / processor identity, as the served Engine's rows do).
            from mlx_vlm.apc import semantic_extra_hash

            salt = semantic_extra_hash(
                media={
                    **mm,
                    "second_per_grid_ts": mi.get("second_per_grid_ts"),
                    "yunshu_media_boundary_schema": "omni-media-v1",
                },
                model=self.model.thinker,
                processor=self.processor,
            )
        return input_ids, ids, pkw, tap, salt


class TalkerTurn:
    """One Talker turn; the existing stream is built only after its text is complete."""

    def __init__(self, speaker, prepared, voice, limit, temperature, chunk_size):
        self.speaker, self.prepared, self.voice = speaker, prepared, voice
        self.limit, self.temperature, self.chunk_size = limit, temperature, chunk_size
        self.generated = []
        self.stream = None

    def feed(self, token, hidden=None):
        self.generated.append(token)

    def finish(self, generated):
        model = self.speaker.model
        input_ids, _, _, tap, _ = self.prepared
        seq = mx.concatenate(
            [input_ids, mx.array(generated, dtype=input_ids.dtype)[None]], axis=1
        )
        embed = model.thinker.language_model.model.embed_tokens(seq)
        hidden = scatter_hidden(
            tap.rows(), tap.positions, int(seq.shape[1]), embed.dtype
        )
        self.stream = talker_audio_stream(
            model,
            input_ids,
            seq,
            hidden,
            embed,
            speaker=self.voice,
            talker_max_new_tokens=self.limit,
            talker_temperature=self.temperature,
            chunk_size=self.chunk_size,
            per_frame=True,
        )

    def audio(self):
        return next(self.stream) if self.stream is not None else WAIT_FOR_TEXT

    def close(self):
        if self.stream is not None:
            self.stream.close()
