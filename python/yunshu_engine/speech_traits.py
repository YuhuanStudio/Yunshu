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
    default_instruct: bool = True  # False: none is made up when the request has none
    native_speed: bool = True  # False: ``speed`` is applied to the produced audio
    chunks_long_text: bool = (
        False  # splits it itself and keeps the speaker across the pieces
    )
    codec_keeps_state: bool = False  # decoder state lives on the model, streamed or not: one request at a time
    stream_keeps_state: bool = (
        False  # the same, but only a streamed request touches that state
    )
    plain_needs_stream: bool = (
        False  # upstream resets the decoder between paragraphs only when streaming
    )
    own_token_limit: bool = False  # the engine's default ``max_tokens`` does not fit
    reference_needs_text: bool = False
    streams_by_interval: bool = False  # yields chunks only with ``stream=True``: every YUNSHU_TTS_STREAM_INTERVAL, 0 = never
    # the method that yields a reply's frames one by one: a reply that is not streamed is stopped between two
    frame_loop: str = ""
    first_sentence_apart: bool = False  # audio only per whole segment: the first sentence is its own when streaming


SPEECH_TRAITS: dict[str, SpeechTraits] = {
    # the streaming vocoder keeps its state on the model; the one-pass decode has none. Upstream takes ``speed``
    # and does not apply it, so the audio is resampled here
    "qwen3_tts": SpeechTraits(
        native_speed=False, stream_keeps_state=True, streams_by_interval=True
    ),
    "kokoro": SpeechTraits(first_sentence_apart=True),
    # S2 Pro: takes a ``voice`` argument and drops it; cloning needs the recording's words; a long text is
    # generated in batches that keep the speaker; the causal codec carries state only when streaming
    "fish_qwen3_omni": SpeechTraits(
        named_voices=False,
        default_instruct=False,
        native_speed=False,
        chunks_long_text=True,
        stream_keeps_state=True,
        streams_by_interval=True,
        own_token_limit=True,
        reference_needs_text=True,
    ),
    # Orpheus: the codec decodes a window of frames with its neighbours and keeps nothing between calls
    "llama": SpeechTraits(streams_by_interval=True),
    # CSM: the Mimi streaming decoder keeps its state on the model (reset before each synthesis)
    "sesame": SpeechTraits(
        codec_keeps_state=True, plain_needs_stream=True, streams_by_interval=True
    ),
    "fish_drama3": SpeechTraits(
        named_voices=False,
        instruct=False,
        native_speed=False,
        chunks_long_text=True,
        codec_keeps_state=True,
        own_token_limit=True,
        streams_by_interval=True,
        reference_needs_text=True,
        frame_loop="_frames",
    ),
}


def speech_traits(model_type: object) -> SpeechTraits:
    return SPEECH_TRAITS.get(str(model_type), SpeechTraits())
