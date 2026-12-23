"""Local custom voices backed by the bounded Files store.

Enrollment records a consent recording; it does not verify speaker identity.
Speech uses the stored reference only with a model that supports ref_audio.
"""

from __future__ import annotations

import asyncio
import io
import json
import time

from fastapi import APIRouter, HTTPException, Request
from starlette.datastructures import UploadFile

from ..auth_guard import check_permission as _check_permission
from ..auth_guard import resolve_owner
from ..files_store import FileStoreError, get_store
from ._api_common import file_access_for

router = APIRouter(tags=["audio"])
_LIMIT = 10 * 1024 * 1024
_MIMES = {
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "audio/ogg",
    "audio/aac",
    "audio/flac",
    "audio/webm",
    "audio/mp4",
}


async def recording(value):
    if not isinstance(value, UploadFile) or value.content_type not in _MIMES:
        raise HTTPException(
            400, "Provide an audio recording with a supported MIME type"
        )
    data = await value.read(_LIMIT + 1)
    if not data or len(data) > _LIMIT:
        raise HTTPException(413, "Recording must be nonempty and at most 10 MiB")

    # Decode now on CPU, before enrollment, so unusable samples do not succeed.
    def decode():
        try:
            import soundfile as sf
        except ImportError as exc:
            raise HTTPException(503, "Voice enrollment requires yunshu[audio]") from exc

        try:
            with sf.SoundFile(io.BytesIO(data)) as source:
                rate = source.samplerate
                if (
                    not source.frames
                    or source.frames / rate > 60
                    or source.frames * source.channels * 2 > _LIMIT
                ):
                    raise ValueError("Decoded recording exceeds enrollment limits")
                samples = source.read(dtype="int16", always_2d=True)
            output = io.BytesIO()
            sf.write(output, samples, rate, format="WAV", subtype="PCM_16")
            if output.tell() > _LIMIT:
                raise ValueError("Decoded recording exceeds 10 MiB")
            return output.getvalue()
        except Exception as exc:
            raise HTTPException(
                400, "Cannot decode recording; use PCM WAV or a supported local codec"
            ) from exc

    return await asyncio.to_thread(decode)


def _meta(store, fid):
    """File metadata as the calling request may see it (files_store.file_access)."""
    from ..files_store import ACCESS

    access = ACCESS.get()
    return store.get_meta_for(fid, *access) if access else store.get_meta(fid)


def put_record(data, record, owner=""):
    store = get_store()
    try:
        blob = store.put(
            data,
            "recording.wav",
            purpose="user_data",
            mime_type="audio/wav",
            owner=owner,
        )
        record["_recording"] = blob["id"]
        # JSON is a normal bounded file, so Files quota and TTL apply to both parts.
        meta = store.put(
            json.dumps(record).encode(),
            "voice.json",
            purpose="user_data",
            mime_type="application/vnd.yunshu.voice+json",
            owner=owner,
        )
    except FileStoreError as exc:
        if "blob" in locals():
            store.delete(blob["id"])
        raise HTTPException(exc.status, exc.message) from exc
    prefix = "cons_" if record["object"] == "audio.voice_consent" else "voice_"
    return {**record, "id": prefix + meta["id"][5:]}


def get_record(identifier, prefix):
    if not isinstance(identifier, str) or not identifier.startswith(prefix):
        raise HTTPException(404, "Local voice or consent not found")
    store = get_store()
    try:
        fid = "file_" + identifier[len(prefix) :]
        meta = _meta(store, fid)
        if meta["mime_type"] != "application/vnd.yunshu.voice+json":
            raise ValueError("Not voice metadata")
        record = json.loads(store.read(fid))
        expected = "audio.voice_consent" if prefix == "cons_" else "audio.voice"
        if record["object"] != expected:
            raise ValueError("Wrong enrollment type")
        _meta(store, record["_recording"])
        return {**record, "id": identifier}
    except (FileStoreError, ValueError, KeyError) as exc:
        raise HTTPException(404, "Local voice or consent not found or expired") from exc


def public(record):
    return {k: v for k, v in record.items() if not k.startswith("_")}


def _owner(request) -> str:
    return resolve_owner(request)


@router.post("/audio/voice_consents")
async def create_consent(request: Request):
    _check_permission(request, "can_infer")
    async with request.form() as form:
        name, language = form.get("name"), form.get("language")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 256:
            raise HTTPException(400, "name must contain 1–256 characters")
        if not isinstance(language, str) or not language.strip() or len(language) > 64:
            raise HTTPException(400, "language is required")
        data = await recording(form.get("recording"))
    record = await asyncio.to_thread(
        put_record,
        data,
        {
            "object": "audio.voice_consent",
            "name": name,
            "language": language,
            "created_at": int(time.time()),
        },
        _owner(request),
    )
    return public(record)


@router.post("/audio/voices")
async def create_voice(request: Request):
    _check_permission(request, "can_infer")
    async with request.form() as form:
        if form.get("type", "audio_sample") != "audio_sample":
            raise HTTPException(
                400,
                "Prompt-designed OpenAI Live voices are unsupported; enroll an audio_sample for local TTS",
            )
        name = form.get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 256:
            raise HTTPException(400, "name must contain 1–256 characters")
        with file_access_for(request):
            consent = get_record(form.get("consent"), "cons_")
        ref_text = form.get("ref_text")
        if ref_text is not None and (
            not isinstance(ref_text, str)
            or not ref_text.strip()
            or len(ref_text) > 32768
        ):
            raise HTTPException(
                400,
                "ref_text must be a nonempty transcript of at most 32768 characters",
            )
        data = await recording(form.get("audio_sample"))
    record = await asyncio.to_thread(
        put_record,
        data,
        {
            "object": "audio.voice",
            "name": name,
            "type": "audio_sample",
            "created_at": int(time.time()),
            "_consent": consent["id"],
            "_ref_text": ref_text,
        },
        _owner(request),
    )
    return public(record)


def delete_record(identifier, prefix) -> None:
    """Remove an enrollment and its recording; 404 when the caller cannot see it."""
    record = get_record(identifier, prefix)
    store = get_store()
    store.delete("file_" + identifier[len(prefix) :])
    store.delete(record["_recording"])


@router.delete("/audio/voices/{voice_id}")
async def delete_voice(voice_id: str, request: Request):
    _check_permission(request, "can_infer")
    with file_access_for(request):
        await asyncio.to_thread(delete_record, voice_id, "voice_")
    return {"id": voice_id, "object": "audio.voice", "deleted": True}


@router.delete("/audio/voice_consents/{consent_id}")
async def delete_consent(consent_id: str, request: Request):
    """Withdrawing consent: voices enrolled with it can no longer be used (``reference_of`` checks it)."""
    _check_permission(request, "can_infer")
    with file_access_for(request):
        await asyncio.to_thread(delete_record, consent_id, "cons_")
    return {"id": consent_id, "object": "audio.voice_consent", "deleted": True}


def reference_of(identifier, engine, ref_text=None) -> tuple[str, str | None]:
    """``(recording path, transcript)`` of a saved voice the caller may use, for a model that can clone it."""
    record = get_record(identifier, "voice_")
    get_record(record["_consent"], "cons_")
    if not engine.is_loaded:
        raise HTTPException(503, "TTS model is not loaded")
    ref_text = ref_text or record.get("_ref_text")
    blocker = engine.clone_blocker(ref_text)
    if blocker:
        raise HTTPException(400, blocker)
    return str(get_store().blob_path(record["_recording"])), ref_text


def resolve_voice(req, engine):
    if isinstance(req.voice, dict):
        identifier = req.voice["id"]
    elif req.voice.startswith("voice_"):
        identifier = req.voice
    else:
        return req
    if req.ref_audio:
        raise HTTPException(400, "Custom voice and ref_audio cannot be combined")
    path, ref_text = reference_of(identifier, engine, req.ref_text)
    return req.model_copy(
        update={"voice": "alloy", "ref_audio": path, "ref_text": ref_text}
    )


def list_custom_voices():
    records = []
    for meta in get_store().list(purpose="user_data"):
        if meta["mime_type"] != "application/vnd.yunshu.voice+json":
            continue
        identifier = "voice_" + meta["id"][5:]
        try:
            record = get_record(identifier, "voice_")
            get_record(record["_consent"], "cons_")
            records.append(public(record))
        except HTTPException:
            continue
    return records
