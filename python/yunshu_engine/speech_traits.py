"""What a speech family cannot do or does itself, declared by ``model_type``; a family not listed is the common
mlx-audio case (named voices, ``instruct``, one call per piece of text)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechTraits:
    named_voices: bool = (
        True  # False: the speaker is sampled unless a reference recording is given
    )
    instruct: bool = True  # False: ``generate`` refuses a voice description
    native_speed: bool = True  # False: ``speed`` is applied to the produced audio
    chunks_long_text: bool = (
        False  # splits it itself and keeps the speaker across the pieces
    )
    codec_keeps_state: bool = (
        False  # streaming state lives on the model: one request at a time
    )
    own_token_limit: bool = False  # the engine's default ``max_tokens`` does not fit
    wants_stream_flag: bool = (
        False  # yields chunk by chunk only when asked with ``stream=True``
    )
    reference_needs_text: bool = False
    streams_by_interval: bool = False  # as wants_stream_flag, every YUNSHU_TTS_STREAM_INTERVAL; 0 = whole segments
    first_sentence_apart: bool = False  # audio only per whole segment: the first sentence is its own when streaming


SPEECH_TRAITS: dict[str, SpeechTraits] = {
    # the streaming vocoder keeps its state on the model
    "qwen3_tts": SpeechTraits(codec_keeps_state=True, streams_by_interval=True),
    "kokoro": SpeechTraits(first_sentence_apart=True),
    # Orpheus: the codec decodes a window of frames with its neighbours and keeps nothing between calls
    "llama": SpeechTraits(streams_by_interval=True),
    # CSM: the Mimi streaming decoder keeps its state on the model (reset before each synthesis)
    "sesame": SpeechTraits(codec_keeps_state=True, streams_by_interval=True),
    "fish_drama3": SpeechTraits(
        named_voices=False,
        instruct=False,
        native_speed=False,
        chunks_long_text=True,
        codec_keeps_state=True,
        own_token_limit=True,
        wants_stream_flag=True,
        reference_needs_text=True,
    ),
}


def speech_traits(model_type: object) -> SpeechTraits:
    return SPEECH_TRAITS.get(str(model_type), SpeechTraits())
