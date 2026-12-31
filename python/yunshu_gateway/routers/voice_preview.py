"""The voices of each speech model with what is known about them, and a short spoken sample of one.

``GET /v1/audio/voices`` (``audio.py``) lists them; ``POST /v1/audio/voices/preview`` has the model itself say a fixed
sentence in one voice. A sample is kept in memory, so asking again answers at once. A preview never unloads a model
without being told to, and gives way to a live talk.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import hashlib
import io
import logging
import wave
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict

from yunshu_engine.model_manager import WouldUnloadError, keeping_loaded
from yunshu_engine.voice_catalog import voices_of

from ..auth_guard import check_permission as _check_permission
from ..error_envelope import format_error_response
from ._api_common import file_access_for, load_media_engine
from .models import check_model_access

logger = logging.getLogger(__name__)

router = APIRouter(tags=["audio"])

# A sample is two short sentences: one is too short for some voices (Kokoro's own note on short utterances).
SENTENCES = {
    "en": "Hello, this is how I sound. I can read your text aloud.",
    "zh": "你好，这就是我的声音。我可以把你的文字念给你听。",
    "zh-TW": "你好，這就是我的聲音。我可以把你的文字唸給你聽。",
    "ja": "こんにちは、これが私の声です。あなたの文章を読み上げます。",
    "ko": "안녕하세요, 제 목소리는 이렇습니다. 글을 소리 내어 읽어 드릴게요.",
    "es": "Hola, así es como sueno. Puedo leer tu texto en voz alta.",
    "fr": "Bonjour, voici ma voix. Je peux lire votre texte à haute voix.",
    "hi": "नमस्ते, मेरी आवाज़ ऐसी है। मैं आपका लिखा हुआ पढ़कर सुना सकती हूँ।",
    "it": "Ciao, questa è la mia voce. Posso leggere il tuo testo ad alta voce.",
    "pt": "Olá, é assim que eu soo. Posso ler o seu texto em voz alta.",
    "de": "Hallo, so klinge ich. Ich kann deinen Text laut vorlesen.",
    "ru": "Здравствуйте, вот как звучит мой голос. Я могу прочитать ваш текст вслух.",
}
# A model up to this size is loaded for a preview without asking, when nothing has to go for it
SMALL_BYTES = 2 * 1024**3
CACHE_BYTES = 16 * 1024**2
_REPLY_TOKENS = 200

_cache: collections.OrderedDict[tuple, bytes] = collections.OrderedDict()
_one_at_a_time: dict[int, asyncio.Lock] = {}


def sentence_language(language: str | None) -> str:
    """The sentence's language for what a client asks: the language itself, its main part, or English."""
    text = (language or "en").strip()
    low = text.lower()
    if low.startswith(("zh-tw", "zh-hant", "zh-hk")):
        return "zh-TW"
    main = low.split("-")[0]
    return main if main in SENTENCES else "en"


def model_folder(registry: Any, model: str) -> tuple[str, str] | None:
    """``(id, folder)`` of a served or registered model, None when there is no such one."""
    manager = registry.model_manager
    if manager is not None:
        name = manager.resolve_model_id(model) or model
        entry = manager.get_entry(name)
        return (name, entry.model_path) if entry else None
    engine = registry.get_engine()
    path = getattr(engine, "_model_path", None)
    if not path or (model and model not in (path, Path(path).name)):
        return None
    return Path(path).name, path


def described(model: str, path: str) -> list[dict[str, Any]] | None:
    """The catalogue of one model as the API lists it; None when the folder does not say what voices it has."""
    found = voices_of(path)
    if found is None:
        return None
    return [
        {"object": "voice", "model": model, "custom": False, "preview": True, **entry}
        for entry in found
    ]


def clear_cache() -> None:
    _cache.clear()


def _fingerprint(path: str) -> str:
    """Changes when the model's files do, so a replaced model is not heard from the cache."""
    digest = hashlib.sha256(path.encode())
    root = Path(path)
    for file in [root / "config.json", *sorted(root.glob("*.safetensors"))]:
        with contextlib.suppress(OSError):
            stat = file.stat()
            digest.update(f"{file.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _keep(key: tuple, sound: bytes) -> None:
    _cache[key] = sound
    _cache.move_to_end(key)
    while sum(len(v) for v in _cache.values()) > CACHE_BYTES and len(_cache) > 1:
        _cache.popitem(last=False)


def talking() -> bool:
    from ..realtime.session import RealtimeSession

    return int(RealtimeSession.live_talks) > 0


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    voice: str
    language: str | None = None
    # the person said yes to loading a big model, or to something else being unloaded for it
    load: bool = False


class RefusedError(Exception):
    """A preview that is not made, with the reason a page can word itself."""

    def __init__(self, status: int, code: str, message: str, **more: Any):
        super().__init__(message)
        self.status, self.code, self.more = status, code, more


def _refuse(status: int, code: str, message: str, **more: Any) -> RefusedError:
    return RefusedError(status, code, message, **more)


def _needs_load(manager: Any, name: str, load: bool) -> None:
    """Nothing is loaded that is big or that would push another model out unless the person said so."""
    entry = manager.get_entry(name)
    if entry is None or entry.is_loaded:
        return
    fit = manager.fit_check(name)
    if fit["verdict"] == "wont_fit":
        raise _refuse(507, "preview_wont_fit", fit["reason"])
    if load:
        return
    out = list(fit.get("would_evict") or ())
    if out or fit["verdict"] != "fits" or fit["needed_bytes"] > SMALL_BYTES:
        raise _refuse(
            409,
            "preview_needs_load",
            f"'{name}' is not loaded. Send load=true to load it for this preview.",
            would_unload=out,
            needed_bytes=fit["needed_bytes"],
        )


async def _speech(
    request: Request, engine: Any, body: PreviewRequest, name: str, text: str
) -> bytes:
    """The sentence from a text-to-speech model, in the voice asked for."""
    from .audio import TTSRequest, _cancellable_engine_call, _speech_instruct
    from .voices import resolve_voice

    req = TTSRequest(model=name, input=text, voice=body.voice, response_format="wav")
    with file_access_for(request):
        req = resolve_voice(req, engine)
    instruct = _speech_instruct(req, engine)
    sound: bytes = await _cancellable_engine_call(
        request,
        lambda cancel: engine.synthesize(
            cancel_event=cancel,
            text=req.input,
            voice=req.voice,
            instruct=instruct,
            ref_audio=req.ref_audio,
            ref_text=req.ref_text,
        ),
    )
    return sound


async def _spoken(
    request: Request, engine: Any, name: str, voice: str, text: str
) -> bytes:
    """The sentence from a model that speaks its own answers: it is asked to repeat it."""
    from ..spoken_chat import audio_bytes, pcm16
    from .omni import _get_omni_engine

    omni = _get_omni_engine(request.app.state.registry, served=engine, model_id=name)
    await omni.aload()
    speaker = omni.resolve_speaker(voice)
    if speaker is None:
        raise _refuse(400, "unknown_voice", f"Unknown voice {voice!r}")
    conversation = [
        {
            "role": "user",
            "content": "Say exactly this, word for word, with nothing before or after it:\n"
            + text,
        }
    ]
    cancel = asyncio.Event()
    pieces: list[bytes] = []
    async with contextlib.aclosing(
        omni.stream(
            "",
            conversation=conversation,
            speaker=speaker,
            thinker_max_new_tokens=_REPLY_TOKENS,
            cancel=cancel,
            cache_store=False,
            sampling={"temperature": 0.0},
        )
    ) as turn:
        async for chunk in turn:
            if await request.is_disconnected():
                cancel.set()
                raise HTTPException(499, "Client disconnected")
            if chunk.kind == "audio":
                pieces.append(pcm16(chunk.data))
    if not pieces:
        raise RuntimeError("the model said nothing")
    wav: bytes = audio_bytes(b"".join(pieces), omni.sample_rate, "wav")
    return wav


def _is_wav(sound: bytes) -> bool:
    try:
        with wave.open(io.BytesIO(sound)) as wav:
            return int(wav.getnframes()) > 0
    except (wave.Error, EOFError):
        return False


@router.post("/audio/voices/preview")
async def preview_voice(body: PreviewRequest, request: Request) -> Response:
    """A short sample of one voice, as WAV."""
    try:
        return await _preview(body, request)
    except RefusedError as e:
        return format_error_response(
            request.url.path, str(e), e.status, code=e.code, x_yunshu=e.more or None
        )


async def _preview(body: PreviewRequest, request: Request) -> Response:
    _check_permission(request, "can_infer")
    check_model_access(request, body.model)
    registry = request.app.state.registry
    found = model_folder(registry, body.model)
    if found is None:
        raise _refuse(404, "model_not_found", f"Model '{body.model}' not found.")
    name, path = found
    listed = described(name, path)
    if body.voice.startswith("voice_"):
        # whose voice it is, is asked before anything is read from the cache
        from .voices import get_record

        with file_access_for(request):
            await asyncio.to_thread(get_record, body.voice, "voice_")
    elif listed is not None and not any(
        body.voice == v["id"] or body.voice in v.get("aliases", ()) for v in listed
    ):
        raise _refuse(400, "unknown_voice", f"'{name}' has no voice {body.voice!r}")
    language = sentence_language(body.language)
    key = (_fingerprint(path), body.voice, language)
    if sound := _cache.get(key):
        _cache.move_to_end(key)
        return Response(
            sound, media_type="audio/wav", headers={"X-Yunshu-Preview": "cached"}
        )
    if talking():
        raise _refuse(
            409, "live_talk_running", "A live talk is running. Try again when it ends."
        )
    lock = _one_at_a_time.setdefault(id(asyncio.get_running_loop()), asyncio.Lock())
    async with lock:
        if await request.is_disconnected():
            raise HTTPException(499, "Client disconnected")
        if sound := _cache.get(key):
            return Response(
                sound, media_type="audio/wav", headers={"X-Yunshu-Preview": "cached"}
            )
        manager = registry.model_manager
        if manager is None:
            engine = registry.get_engine()
        else:
            _needs_load(manager, name, body.load)
            try:
                # what is free on the Mac is judged by the load itself: without a yes it unloads nothing either
                with contextlib.nullcontext() if body.load else keeping_loaded():
                    engine = await load_media_engine(manager, name)
            except WouldUnloadError as e:
                raise _refuse(
                    409,
                    "preview_needs_load",
                    f"'{name}' is not loaded. Send load=true to load it for this preview.",
                    would_unload=e.names,
                    needed_bytes=manager.fit_check(name)["needed_bytes"],
                ) from None
        if engine is None:
            raise _refuse(404, "model_not_found", f"Model '{name}' not found.")
        from yunshu_engine.tts_engine import TTSEngine

        try:
            if isinstance(engine, TTSEngine):
                sound = await _speech(request, engine, body, name, SENTENCES[language])
            else:
                sound = await _spoken(
                    request, engine, name, body.voice, SENTENCES[language]
                )
        except (HTTPException, RefusedError):
            raise
        except MemoryError:
            raise _refuse(507, "preview_wont_fit", "Out of GPU memory") from None
        except (ValueError, ImportError) as e:
            raise _refuse(400, "preview_failed", str(e)) from None
        except Exception as e:  # noqa: BLE001 - the reason is for the log, not for the caller
            logger.error("voice preview of %s failed", name, exc_info=True)
            raise _refuse(
                500,
                "preview_failed",
                f"The sample could not be made ({type(e).__name__})",
            ) from None
        if not _is_wav(sound):
            raise _refuse(500, "preview_failed", "The model produced no sound")
        _keep(key, bytes(sound))
        return Response(
            bytes(sound), media_type="audio/wav", headers={"X-Yunshu-Preview": "made"}
        )
