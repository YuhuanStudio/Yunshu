"""OpenAI Realtime events for a native one-second duplex row.

The model makes turns. The socket reader never waits for a generated second and
never starts VAD, ASR, or a separate speech engine.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import copy
import io
import json
import math
import re
import time
import uuid

import numpy as np
from PIL import Image

from yunshu_engine.asr_live import Resampler
from yunshu_engine.duplex_session import close_session, context_tokens
from yunshu_engine.round_driver.duplex import DuplexClosedError

from . import audio_codec, duplex_captions, events, response_text, wire_ga
from . import voice as voices
from .conversation import ConversationItem
from .session_config import FACTS, _is_valid_realtime_voice

SEND_TIMEOUT_S = 10.0  # a socket write that takes this long ends the session
MODEL_RATE = 16000  # what the model hears
INPUT_RATES = (8000, 16000, 24000, 44100, 48000)
_G711 = {
    "g711_ulaw": audio_codec.decode_g711_ulaw,
    "g711_alaw": audio_codec.decode_g711_alaw,
}


class Hearing:
    """The client's sound at its declared rate and codec, as one stream of 16 kHz PCM16."""

    def __init__(self, fmt: str, rate: int):
        self.fmt, self.rate = fmt, rate
        self.decode = _G711.get(fmt)
        self.resample = None if rate == MODEL_RATE else Resampler(rate, MODEL_RATE)
        # what the model's rate cannot hold is taken out first; causal, so a second of sound stays a second
        self.taps = self.past = None
        if rate > MODEL_RATE:
            at = np.arange(63) - 31
            cutoff = 0.95 * MODEL_RATE / rate
            taps = np.sinc(cutoff * at) * np.hamming(at.size)
            self.taps = (taps / taps.sum()).astype(np.float32)
            self.past = np.zeros(at.size - 1, np.float32)

    def pcm_bytes(self, data: bytes) -> int:
        """About how many bytes of 16 kHz PCM16 ``data`` will become."""
        samples = len(data) if self.decode else len(data) // 2
        return samples * MODEL_RATE // self.rate * 2

    def __call__(self, data: bytes) -> bytes:
        if self.decode:
            data = bytes(self.decode(data))
        if self.resample is None:
            return data
        x = np.frombuffer(data, dtype="<i2").astype(np.float32)
        if self.taps is not None and self.past is not None and x.size:
            joined = np.concatenate([self.past, x])
            self.past = joined[-self.past.size :]
            x = np.convolve(joined, self.taps, "valid").astype(np.float32)
        out = self.resample(x)
        return bytes(np.clip(out, -32768, 32767).astype("<i2").tobytes())


# What ordinary Realtime clients set in their first message and a live talk decides by itself: taken, and
# ``session.updated`` states what holds (no turn detector, speed 1).
_DECIDED_HERE = frozenset(
    {
        "turn_detection",
        "input_audio_noise_reduction",
        "speed",
        "max_response_output_tokens",
        "truncation",
        "include",
        "tracing",
        "prompt",
    }
)


def effective(session, data: dict) -> dict:
    """``data`` of a session.update as far as a live talk takes it."""
    said = session.session.to_dict()  # a session sent back as it was given
    data = {
        k: v
        for k, v in data.items()
        if k not in _DECIDED_HERE
        and k not in FACTS
        and not (k in ("model", "x_yunshu_speech_model") and v == said.get(k))
    }
    words = data.get("input_audio_transcription")
    if "input_audio_transcription" in data and not (
        isinstance(words, dict) and words.get("model")
    ):
        data["input_audio_transcription"] = None  # no model named: no captions
    modalities = data.get("modalities")
    if isinstance(modalities, list) and "audio" in modalities:
        data["modalities"] = ["audio"]  # words always come with the sound
    voice = voices.voice_id(data.get("voice"))
    if (
        isinstance(voice, str)
        and voice.lower() not in session.session.duplex_voices
        and _is_valid_realtime_voice(voice)
    ):
        data["voice"] = "alloy"  # an OpenAI voice name stands for the default voice
    return data


def declared_input(session, words: dict, ga: bool) -> tuple[str | None, int | None]:
    """``(codec, sample rate)`` the client declares in a ``session.update``, in either dialect; None: not said."""
    if not ga:
        fmt = words.get("input_audio_format")
        return (fmt, 8000 if fmt in _G711 else 24000) if fmt else (None, None)
    audio = words.get("audio") or {}
    output = (audio.get("output") or {}).get("format")
    if isinstance(output, dict) and (
        output.get("type") != "audio/pcm" or output.get("rate", 24000) != 24000
    ):
        raise ValueError("Duplex output must be audio/pcm at 24000 Hz")
    fmt = (audio.get("input") or {}).get("format")
    if not isinstance(fmt, dict):
        return None, None
    kind = fmt.get("type")
    if kind in ("audio/pcmu", "audio/pcma"):
        return ("g711_ulaw" if kind == "audio/pcmu" else "g711_alaw"), 8000
    rate = fmt.get("rate", 24000)
    if kind != "audio/pcm" or rate not in INPUT_RATES:
        rates = ", ".join(map(str, INPUT_RATES))
        raise ValueError(
            f"Duplex input must be audio/pcm at {rates} Hz, audio/pcmu or audio/pcma"
        )
    return "pcm16", rate


def enabled(session):
    engine = session._resolve_engine()
    check = getattr(engine, "can_duplex", None)
    return (
        getattr(session, "_secret_kind", "realtime") != "transcription"
        and callable(check)
        and check() is True
    )


def configure(session):
    if not enabled(session):
        return
    session.session.turn_detection = None
    session.session.input_audio_transcription = None
    session.session.modalities = ["audio"]
    session.session.duplex = True
    voices = getattr(session._resolve_engine(), "duplex_voices", lambda: ["alloy"])
    session.session.duplex_voices = voices()
    session.session.duplex_context_tokens = context_tokens(session._resolve_engine())


class DuplexRealtime:
    def __init__(self, session):
        self.s = session
        self.engine = session._resolve_engine()
        self.row = None
        self.threshold = None
        self.task = None
        self.pcm = bytearray()  # 16 kHz PCM16 short of a second
        self.hearing: Hearing | None = None
        self.captions: duplex_captions.Captions | None = None
        self.picture = None
        self.response_id = self.item = None
        self.output = []
        self.parts = []
        self.duration = 0
        self.pending_calls: set[str] = set()
        self.send_lock = asyncio.Lock()
        self.closed = False
        self.admitted = False

    async def send(self, type_, /, **words):
        # A slow transport must not pin a model indefinitely. The model never waits on a socket write; while one
        # takes long the row sheds the oldest sound.
        await asyncio.wait_for(
            self.s.send_event(events._event(type_, **words)), SEND_TIMEOUT_S
        )

    async def ensure(self):
        if self.closed:
            raise ValueError("Duplex session has ended; reconnect to start a new one")
        if self.engine is not self.s._resolve_engine() or not self.engine.is_running:
            raise ValueError("Duplex model changed or unloaded; reconnect")
        if self.row is None:
            if not await self.s._admit_key():
                raise ValueError("Duplex session was refused by the API key quota")
            self.admitted = True
            cfg = self.s.session
            try:
                self.row = await self.engine.open_duplex(
                    voice=cfg.voice,
                    instructions=cfg.instructions,
                    tools=response_text._chat_tools(cfg.tools)
                    if cfg.tool_choice != "none"
                    else [],
                    temperature=cfg.temperature,
                )
            except BaseException:
                self.release_key()
                raise
            self.row.speak_threshold = self.threshold
            self.task = asyncio.create_task(self.read())

    async def read(self):
        try:
            while True:
                kind, value, sound = await self.row.receive()
                epoch = self.row.epoch
                async with self.send_lock:
                    if epoch != self.row.epoch and not self.row.control(
                        (kind, value, sound)
                    ):
                        continue
                    if kind == "speech":
                        await self.speech(value, sound)
                    elif kind == "listen":
                        if self.response_id:
                            await self.finish("completed")
                    elif kind == "tool":
                        await self.tool(value)
                    elif kind == "ready":
                        await self.send("x_yunshu.duplex.ready")
                    elif kind == "step":
                        await self.send("x_yunshu.duplex.step", **value)
                    elif kind == "usage" and self.s._key_id:
                        from ..security import key_store

                        key_store.get_store().account(self.s._key_id, *value)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # The terminal error is visible even if there was no spoken response.
            self.closed = True
            with contextlib.suppress(Exception):
                async with self.send_lock:
                    await self.finish("failed")
                    await self.send(
                        "error",
                        error={
                            "type": "server_error",
                            "code": "duplex_ended",
                            "message": str(exc),
                        },
                    )
        finally:
            if self.row is not None:
                await close_session(self.engine, self.row)
            self.release_key()

    def release_key(self):
        if self.admitted:
            self.admitted = False
            if self.s._key_id:
                from ..security import key_store

                key_store.get_store().release(self.s._key_id)

    async def begin(self):
        if self.response_id:
            return
        self.s._used_at = time.monotonic()
        await self.s._hold_models(goes_on=True)
        self.response_id = f"resp_{uuid.uuid4().hex[:16]}"
        self.output, self.parts, self.duration = [], [], 0
        self.s._response_outputs = {}
        await self.send(
            "response.created",
            response={
                "id": self.response_id,
                "status": "in_progress",
                "modalities": ["audio"],
                "output": [],
            },
        )

    async def speech(self, step, sound):
        self.s._used_at = time.monotonic()
        await self.begin()
        if self.item is None:
            self.item = ConversationItem(
                f"item_{uuid.uuid4().hex[:24]}",
                "message",
                role="assistant",
                content=[{"type": "audio", "transcript": ""}],
            )
            self.item.status = "in_progress"
            self.s.conversation.add_item(self.item)
            self.output.append(self.item)
            await self.send(
                "response.output_item.added",
                response_id=self.response_id,
                output_index=len(self.output) - 1,
                item=self.item.to_dict(),
            )
            await self.send(
                "response.content_part.added",
                response_id=self.response_id,
                item_id=self.item.item_id,
                output_index=len(self.output) - 1,
                content_index=0,
                part=self.item.content[0],
            )
        index = self.output.index(self.item)
        common = dict(
            response_id=self.response_id,
            item_id=self.item.item_id,
            output_index=index,
            content_index=0,
        )
        samples = np.asarray(sound, np.float32).reshape(-1)
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        if pcm:
            await self.send(
                "response.audio.delta", **common, delta=base64.b64encode(pcm).decode()
            )
            self.duration += len(samples) / 24
            self.parts.append([self.duration, step.text])
            self.item.content[0]["transcript"] += step.text
            self.item.content[0]["duration_ms"] = self.duration
            # A transcript is committed only after its corresponding audio left.
            await self.send(
                "response.audio_transcript.delta", **common, delta=step.text
            )
        if step.turn_end:
            await self.finish("completed")

    async def tool(self, call):
        if call.error:
            await self.send(
                "error",
                error={
                    "type": "server_error",
                    "code": "duplex_tool_call_invalid",
                    "message": call.error,
                },
            )
            return
        if len(self.pending_calls) >= 32:
            raise DuplexClosedError("Too many outstanding duplex tool calls")
        solo = self.response_id is None
        await self.begin()
        item = ConversationItem(
            f"item_{uuid.uuid4().hex[:24]}",
            "function_call",
            call_id=call.id,
            name=call.name,
            arguments=json.dumps(call.arguments, ensure_ascii=False),
        )
        item.status = "completed"
        index = len(self.output)
        self.output.append(item)
        self.s.conversation.add_item(item)
        common = dict(
            response_id=self.response_id,
            item_id=item.item_id,
            output_index=index,
            call_id=call.id,
        )
        await self.send(
            "response.output_item.added",
            response_id=self.response_id,
            output_index=index,
            item={**item.to_dict(), "status": "in_progress", "arguments": ""},
        )
        await self.send(
            "response.function_call_arguments.delta", **common, delta=item.arguments
        )
        await self.send(
            "response.function_call_arguments.done",
            **common,
            arguments=item.arguments,
            name=call.name,
        )
        await self.send(
            "response.output_item.done",
            response_id=self.response_id,
            output_index=index,
            item=item.to_dict(),
        )
        self.pending_calls.add(call.id)
        if solo:
            await self.finish("completed")

    async def finish(self, status):
        if not self.response_id:
            return
        if self.item is not None:
            item = self.item
            item.status = "completed" if status == "completed" else "incomplete"
            common = dict(
                response_id=self.response_id,
                item_id=item.item_id,
                output_index=self.output.index(item),
                content_index=0,
            )
            self.s.__dict__.setdefault("_spoken_pieces", {})[item.item_id] = list(
                self.parts
            )
            # Keep transcript alignments only for conversation items still retained.
            kept = {i.item_id for i in self.s.conversation.items}
            self.s._spoken_pieces = {
                k: v for k, v in self.s._spoken_pieces.items() if k in kept
            }
            await self.send(
                "response.audio_transcript.done",
                **common,
                transcript=item.content[0]["transcript"],
            )
            await self.send("response.audio.done", **common)
            await self.send(
                "response.content_part.done", **common, part=item.content[0]
            )
            await self.send(
                "response.output_item.done",
                response_id=self.response_id,
                output_index=self.output.index(item),
                item=item.to_dict(),
            )
            await self.send("conversation.item.created", item=item.to_dict())
        await self.send(
            "response.done",
            response={
                "id": self.response_id,
                "status": status,
                "output": [i.to_dict() for i in self.output],
            },
        )
        self.response_id = self.item = None
        self.output = []

    def listen_speak(self, value):
        """The one control that may change while the talk goes on: it touches no cache."""
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0 <= value <= 1
        ):
            raise ValueError("x_yunshu_speak_threshold must be a number from 0 to 1")
        self.threshold = self.s.session.duplex_speak_threshold = float(value)
        if self.row is not None:
            self.row.speak_threshold = self.threshold

    async def cancel(self):
        if self.row is not None:
            self.row.interrupt()
        self.s._drop_queued_audio()
        async with self.send_lock:
            await self.finish("cancelled")

    async def close(self):
        self.closed = True
        if self.row is not None:
            self.row.interrupt()
        if self.task is not None:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        if self.row is not None:
            await close_session(self.engine, self.row)
        if self.captions is not None:
            await self.captions.close()
        self.pcm.clear()
        self.picture = None
        self.pending_calls.clear()
        self.release_key()

    async def append(self, event):
        await self.ensure()
        if not await self.s._check_key():
            await self.close()
            return
        try:
            data = base64.b64decode(event.get("audio", ""), validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("audio must be base64") from exc
        cfg = self.s.session
        said = (cfg.input_audio_format, cfg.duplex_input_rate)
        if self.hearing is None or (self.hearing.fmt, self.hearing.rate) != said:
            self.hearing = Hearing(*said)
        if self.hearing.decode is None and len(data) % 2:
            raise ValueError("Duplex PCM16 audio must contain complete 16-bit samples")
        # Two seconds waiting in the row plus at most a partial second here. Both are asked before the resampler
        # takes the sound, so that a refused append consumes nothing of it.
        coming = len(self.pcm) + self.hearing.pcm_bytes(data)
        if coming > 64000:
            raise ValueError(
                "Duplex audio append is too large; send at most two seconds"
            )
        if not self.row.fits(coming // 32000):
            raise ValueError(
                "Duplex input is more than two seconds ahead of real time; send at the pace of the microphone"
            )
        heard_now = self.hearing(data)
        pending = self.pcm + heard_now
        seconds = []
        while len(pending) >= 32000:
            sound = (
                np.frombuffer(bytes(pending[:32000]), dtype="<i2").astype(np.float32)
                / 32768
            )
            seconds.append((sound, self.picture if not seconds else None))
            del pending[:32000]
        if seconds:
            self.row.append_seconds(seconds)
            self.picture = None
        self.pcm = pending
        if duplex_captions.wanted(self.s):
            if self.captions is None:
                self.captions = duplex_captions.Captions(self.s, self)
            await self.captions.feed(heard_now)

    async def create_item(self, event):
        item = event.get("item")
        if not isinstance(item, dict):
            raise ValueError("item must be an object")
        item_id = item.get("id")
        if item_id is not None and (
            not isinstance(item_id, str)
            or not item_id
            or len(item_id) > 64
            or self.s.conversation.has_item(item_id)
        ):
            raise ValueError("item.id must be unique and contain 1 to 64 characters")
        if event.get("previous_item_id") or item.get("previous_item_id"):
            raise ValueError(
                "Duplex items append in arrival order; previous_item_id is unavailable"
            )
        if item.get("type") == "function_call_output":
            await self.ensure()
            call_id = item.get("call_id")
            if call_id not in self.pending_calls:
                raise ValueError("No duplex function call is waiting for this call_id")
            result = item.get("output", "")
            if not isinstance(result, str) or len(result) > 65536:
                raise ValueError(
                    "Function output must be a string of at most 65536 characters"
                )
            self.row.tool_result(call_id, result)
            self.pending_calls.remove(call_id)
        elif typed_words(item) is not None:
            words = typed_words(item)
            await self.ensure()
            self.row.type_text(words)
        else:
            parts = item.get("content") or []
            if (
                not isinstance(parts, list)
                or not parts
                or not isinstance(parts[0], dict)
                or item.get("type", "message") != "message"
                or item.get("role") != "user"
                or len(parts) != 1
                or parts[0].get("type") != "input_image"
            ):
                raise ValueError(
                    "Live items accept one user input_text or input_image, or a function_call_output"
                )
            if self.picture is not None:
                raise ValueError("Only one picture may accompany the next second")
            self.picture = picture_of(parts[0].get("image_url"))
        await self.s._handle_conversation_item_create(event)


MAX_WORDS = 2000  # characters of typed words or of an app event
EVENT_KIND = re.compile(r"[A-Za-z0-9_.-]{1,32}")


def checked_words(text) -> str:
    if not isinstance(text, str) or not 0 < len(text) <= MAX_WORDS:
        raise ValueError(f"text must hold 1 to {MAX_WORDS} characters")
    return text


def typed_words(item: dict) -> str | None:
    """The words of a user message that is one ``input_text`` part, else None."""
    parts = item.get("content")
    if (
        item.get("type", "message") != "message"
        or item.get("role") != "user"
        or not isinstance(parts, list)
        or len(parts) != 1
        or not isinstance(parts[0], dict)
        or parts[0].get("type") != "input_text"
    ):
        return None
    return checked_words(parts[0].get("text"))


def picture_of(url):
    if (
        not isinstance(url, str)
        or not url.startswith("data:image/")
        or ";base64," not in url
    ):
        raise ValueError("Duplex pictures must be base64 image data URLs")
    if len(url) > 1400000:
        raise ValueError("Duplex picture exceeds 1 MiB")
    try:
        raw = base64.b64decode(url.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as picture:
            # the size is read from the header: a picture is refused before its pixels are decoded
            if max(picture.size) > 4096 or min(picture.size) < 1:
                raise ValueError("Duplex pictures must be at most 4096 by 4096 pixels")
            shown = picture.convert("RGB")
            shown.thumbnail((1024, 1024))  # what the model is shown
            return shown
    except (OSError, binascii.Error) as exc:
        raise ValueError("Invalid duplex image") from exc


async def handle(session, event):
    live = session.__dict__.get("_duplex")
    if live is None and not enabled(session):
        return False
    if live is None:
        configure(session)
        live = session._duplex = DuplexRealtime(session)
    kind = event.get("type")
    try:
        words = event.get("session")
        if (
            kind == "session.update"
            and isinstance(words, dict)
            and "x_yunshu_speak_threshold" in words
        ):
            live.listen_speak(words["x_yunshu_speak_threshold"])
            rest = {k: v for k, v in words.items() if k != "x_yunshu_speak_threshold"}
            event = {**event, "session": rest}
        codec = rate = None
        words = event.get("session")
        if kind == "session.update" and isinstance(words, dict):
            codec, rate = declared_input(session, words, session.dialect == "ga")
        if session.dialect == "ga":
            event = wire_ga.from_ga(event)
        if kind == "session.update":
            data = event.get("session") or {}
            if not isinstance(data, dict):
                raise ValueError("session must be an object")
            data = effective(session, data)
            allowed = {
                "instructions",
                "voice",
                "temperature",
                "tools",
                "tool_choice",
                "modalities",
                "input_audio_transcription",
                "input_audio_format",
                "output_audio_format",
                "type",
                "id",
                "object",
            }
            if extra := set(data) - allowed:
                raise ValueError(
                    f"Unsupported duplex settings: {', '.join(sorted(extra))}"
                )
            if live.row is not None:
                # Caches contain the session prompt/tools/voice. Do not claim a
                # configuration change that did not reach those caches.
                for key, value in data.items():
                    # captions are beside the talk: no cache knows of them
                    if key not in {
                        "type",
                        "id",
                        "object",
                        "input_audio_transcription",
                    } and value != getattr(session.session, key, None):
                        raise ValueError(
                            "Live configuration is fixed after audio starts; reconnect to change it"
                        )
            cfg = copy.deepcopy(session.session)
            cfg.update({k: v for k, v in data.items() if k != "type"})
            if cfg.last_errors:
                raise ValueError(str(cfg.last_errors))
            if cfg.output_audio_format != "pcm16":
                raise ValueError("Duplex output is PCM16 at 24000 Hz")
            if codec is not None:
                if live.row is not None and rate != cfg.duplex_input_rate:
                    raise ValueError(
                        "Live configuration is fixed after audio starts; reconnect to change it"
                    )
                cfg.duplex_input_rate = rate
            if cfg.tool_choice not in ("auto", "none"):
                raise ValueError("Duplex tool_choice supports auto or none")
            if cfg.modalities != ["audio"]:
                raise ValueError("Duplex output modalities must be [audio]")
            if (
                cfg.input_audio_transcription
                != session.session.input_audio_transcription
                and live.captions is not None
            ):
                await live.captions.close(notify=True)
                live.captions = None
            session.session = cfg
            notice = (
                await session._start_asr_load("session.updated")
                if duplex_captions.wanted(session)
                else None
            )
            await live.send(
                "session.updated",
                session=cfg.to_dict(),
                **({"x_yunshu_notice": notice} if notice else {}),
            )
        elif kind == "input_audio_buffer.append":
            await live.append(event)
        elif kind == "input_audio_buffer.commit":
            if live.pcm:
                raise ValueError(
                    "Duplex consumes complete seconds automatically; append the rest of this second"
                )
            await live.send(
                "input_audio_buffer.committed", item_id=f"item_{uuid.uuid4().hex[:24]}"
            )
        elif kind == "input_audio_buffer.clear":
            live.pcm.clear()
            live.picture = None
            await live.send("input_audio_buffer.cleared")
        elif kind == "conversation.item.create":
            await live.create_item(event)
        elif kind == "x_yunshu.duplex.app_event":
            name = event.get("kind", "event")
            if not isinstance(name, str) or not EVENT_KIND.fullmatch(name):
                raise ValueError("kind must be 1 to 32 letters, digits, _ . or -")
            text = checked_words(event.get("text"))
            await live.ensure()
            live.row.app_event(name, text)
            await live.send("x_yunshu.duplex.app_event.added", kind=name)
        elif kind in ("response.cancel", "output_audio_buffer.clear"):
            await live.cancel()
            if kind == "output_audio_buffer.clear":
                await live.send("output_audio_buffer.cleared")
        elif kind == "response.create":
            if event.get("response"):
                raise ValueError(
                    "Live responses use session configuration; per-response overrides are unavailable"
                )
            await live.ensure()
        elif kind == "conversation.item.truncate":
            # Complete one-second pieces only: conservative alignment. A partial
            # piece has no word timestamps and is not claimed as heard.
            target = session.conversation.get_item(event.get("item_id"))
            end = event.get("audio_end_ms", 0)
            if (
                target is None
                or target.item_type != "message"
                or target.role != "assistant"
                or not target.content
                or target.content[0].get("type") != "audio"
                or not isinstance(end, (int, float))
                or isinstance(end, bool)
                or not math.isfinite(end)
                or end < 0
                or event.get("content_index", 0) != 0
            ):
                raise ValueError("Invalid duplex audio truncation")
            await live.cancel()
            parts = session.__dict__.get("_spoken_pieces", {}).get(target.item_id, [])
            target.content[0]["transcript"] = "".join(
                text for until, text in parts if until <= end
            )
            target.content[0]["audio_end_ms"] = end
            await live.send(
                "conversation.item.truncated",
                item_id=target.item_id,
                content_index=0,
                audio_end_ms=end,
                x_yunshu_transcript_alignment="complete_audio_chunks",
            )
        elif kind == "conversation.item.retrieve":
            await session._handle_conversation_item_retrieve(event)
        elif kind == "conversation.item.delete":
            raise ValueError(
                "A live cache cannot delete past input; reconnect to reset the conversation"
            )
        else:
            raise ValueError(f"Unsupported duplex event: {kind}")
    except (ValueError, DuplexClosedError) as exc:
        await session._client_error(str(exc), code="duplex_invalid_event")
    return True
