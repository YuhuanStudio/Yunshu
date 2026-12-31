"""MiniCPM's slot protocol and local voice behind a round-driver live row."""

from __future__ import annotations

import time
from dataclasses import replace

import mlx.core as mx
import numpy as np

from ...round_driver.contracts import cache_buffers
from .duplex import SAMPLE_RATE, DuplexConfig, DuplexSession
from .voice_stream import VoiceStream


def heard(sound, noise):
    """A second of digital silence (a muted microphone) gets the noise of a quiet room.

    The model was trained on recordings. Given exact zeros it started to talk unasked in the voice sample's words
    (probability of speaking 1.0 where the same silence with -60 dB of noise gave 0.0)."""
    if np.abs(sound).max(initial=0.0) >= 1e-4:
        return sound
    return noise.normal(0.0, 1e-3, sound.shape).astype(np.float32)


class LiveBackend:
    def __init__(
        self,
        model,
        processor,
        speaker,
        voice,
        instructions,
        tools,
        temperature,
        *,
        context_tokens=32768,
    ):
        speaker._load()
        name = voice.lower()
        # The generic Realtime default denotes the checkpoint's default local voice.
        if name == "alloy":
            name = sorted(speaker.assets.voices)[0]
        if name not in speaker.assets.voices:
            raise ValueError(f"Unknown reference voice: {voice}")
        prompt = mx.load(str(speaker.assets.voices[name]))
        self.decoder = VoiceStream(speaker._flow, speaker._vocoder, prompt)
        self.session = DuplexSession(
            model,
            processor,
            speaker._head.tts,
            DuplexConfig(
                system_prompt=instructions or None,
                tools=tools,
                temperature=temperature,
                video=True,
                context_tokens=context_tokens,
            ),
        )
        from mlx_vlm.utils import load_audio

        # mono at the model's rate, resampled as every other sound it hears
        self.voice = load_audio(str(speaker.assets.references[name]), sr=SAMPLE_RATE)
        self.muted = False
        self.busy = self.cancel_asked = (
            False  # a second in progress, and a stop that came during it
        )
        self.noise = np.random.default_rng(0)
        self.last_fed = self.last_generated = 0

    def start(self):
        yield from self.session.reset(self.voice)
        self.voice = None

    def second(self, sound, picture, emit):
        started = time.monotonic()
        self.muted = self.cancel_asked = False
        self.busy = True

        def spoken(step):
            if self.muted:
                return
            audio = self.decoder(step.speech_tokens, final=step.turn_end)
            emit(("speech", replace(step, tool_calls=[]), audio))

        try:
            step = yield from self.session.step(
                heard(sound, self.noise), on_speech=spoken, picture=picture
            )
        finally:
            self.busy = False
        if self.cancel_asked and self.session.in_turn:
            self.session.cut = True  # the turn this second opened or went on with

        if not step.speaking:
            emit(("listen", step, None))
        for call in step.tool_calls:
            emit(("tool", call, None))
        fed, generated = self.session.fed_tokens, self.session.generated_tokens
        output = generated - self.last_generated
        emit(("usage", (max(0, fed - self.last_fed - output), output), None))
        self.last_fed, self.last_generated = fed, generated
        emit(
            (
                "step",
                {
                    "index": self.session.seconds,
                    "input_audio_ms": 1000,
                    "elapsed_ms": (time.monotonic() - started) * 1000,
                    "speaking": step.speaking,
                    "speak_probability": step.speak_probability,
                    "owned_tensor_bytes": self.nbytes,
                },
                None,
            )
        )

    def set_speak_threshold(self, value):
        """How sure the model must be before it starts a reply of its own; 1 keeps it listening."""
        self.session.config.speak_threshold = value

    def interrupt(self):
        # Clients send a cancel whenever the person starts to talk, mostly with nothing being said: only a spoken
        # turn is cut. A cut with none would write a turn's end and keep the next answer back.
        self.muted = True
        if self.session.in_turn:
            # the next second writes the reference's turn-end markers; one in flight finishes its cache writes
            self.session.cut = True
        elif self.busy:
            self.cancel_asked = True
        else:
            return
        self.decoder.restart()

    def tool_result(self, call_id, result):
        self.session.tool_result(call_id, result)

    def type_text(self, text):
        self.session.type_text(text)

    def app_event(self, kind, text):
        self.session.app_event(kind, text)

    @property
    def nbytes(self):
        arrays = []
        s = self.session
        for cache in (
            getattr(s, "cache", None),
            getattr(s, "speech_cache", None),
            getattr(s, "hearing_cache", None),
        ):
            if cache:
                arrays.extend(cache_buffers(cache))
        arrays.extend([s.mel.pending, s.mel.buffer])
        if self.voice is not None:
            arrays.append(self.voice)

        def collect(value):
            if isinstance(value, (mx.array, np.ndarray)):
                arrays.append(value)
            elif isinstance(value, dict):
                for part in value.values():
                    collect(part)
            elif isinstance(value, (list, tuple)):
                for part in value:
                    collect(part)

        # Session tensors only: flow/vocoder weights belong to the loaded model.
        collect(self.decoder.flow.state)
        collect(self.decoder.flow.start)
        for name in ("noise", "speaker", "mods"):
            collect(getattr(self.decoder.flow, name))
        for name in ("key", "mel", "wave", "phase"):
            collect(getattr(self.decoder.stream, name))
        return sum(a.nbytes for a in {id(a): a for a in arrays}.values())

    def close(self):
        self.session.close()
        # mx.compile(bound_method) owns the FlowStream it closes over. Break that
        # cycle explicitly: cache release cannot wait for a later Python GC.
        self.decoder.flow.solve = None
        self.decoder.flow.state.clear()
        self.decoder.flow.start.clear()
        self.decoder.flow.mods.clear()
        self.decoder = None
        self.voice = None
