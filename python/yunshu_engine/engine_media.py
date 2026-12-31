"""Media input for the Engine: image / audio / video extraction from chat messages, base64 and URL
downloads (network policy), temp-file bookkeeping and video frame loading.

Moved verbatim from engine.py (ARCH s12, no behaviour change). Engine inherits MediaMixin.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import logging
import math
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from yunshu_common.big_text import decode_base64

from . import engagement, fallbacks, netguard, settings, video_sound
from .arch import registry
from .paths import confine_local_media, private_media_dir
from .video_input import (
    FrameGroup,
    decode_budget_bytes,
    frame_times,
    load_video_file,
)

logger = logging.getLogger("yunshu_engine.engine")

# Per-request temp-file registry. Set to a fresh list at the start of each
# generate()/generate_stream() call so cleanup deletes EXACTLY the files THIS request
# created — identity-based, not the old positional `_temp_files[offset:]` slice that
# raced (offset captured before the extraction `await`s, so two concurrent requests —
# or a single n>1 request via asyncio.gather — captured the same offset and one deleted
# the other's images mid-inference). ContextVars copy-on-task-create, so sibling tasks
# stay isolated. Registration still mirrors into the engine's global list for stop() sweep.
_request_temp_files: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "vlm_request_temp_files", default=None
)


async def _resolve_media_target(url: str):
    """SSRF protection for remote media: one shared network policy (see ``netguard``) resolves
    the host off the event loop and refuses private, loopback, link-local, CGNAT, multicast,
    reserved and IPv4-mapped IPv6 addresses. Raises ValueError("SSRF blocked: ...")."""
    from .netguard import UrlNotAllowedError, resolve_target

    try:
        return await resolve_target(url, allow_private=False)
    except UrlNotAllowedError as e:
        raise ValueError(f"SSRF blocked: {e}") from e


class MediaMixin:
    # Provided by Engine (declared for the type checker only; no attribute is created here).
    _config: dict
    _processor: Any
    _temp_files: list[str] | None
    _temp_files_lock: threading.Lock

    # ── Image Extraction ──

    def _newest_image_only(self, messages: list[dict]) -> list[dict]:
        """For a model that reads one image per request: the conversation with only its newest image, in the turn it
        came with (keeping the first made every later question about the first picture)."""
        if str((self._config or {}).get("model_type", "")) not in registry.collect(
            "single_image_only_types"
        ):
            return messages
        found = [
            (i, j)
            for i, msg in enumerate(messages)
            if isinstance(msg.get("content"), list)
            for j, part in enumerate(msg["content"])
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        if len(found) < 2:
            return messages
        logger.warning(
            "model reads one image per request: keeping the newest of %d", len(found)
        )
        old = set(found[:-1])
        return [
            {
                **msg,
                "content": [
                    p for j, p in enumerate(msg["content"]) if (i, j) not in old
                ],
            }
            if isinstance(msg.get("content"), list)
            else msg
            for i, msg in enumerate(messages)
        ]

    async def _extract_images(self, messages: list[dict]) -> list[str]:
        paths = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        # defensive — image_url may be the canonical {"url":…}
                        # object OR the OpenAI bare-string variant. .get("url") on a str
                        # raised AttributeError → 500; the gateway normalizes this now, but
                        # guard here too (other callers feed the engine directly).
                        _iu = part.get("image_url", {})
                        url = (
                            _iu.get("url", "")
                            if isinstance(_iu, dict)
                            else (_iu if isinstance(_iu, str) else "")
                        )
                        if url.startswith("data:image"):
                            paths.append(await self._save_base64_image(url))
                        elif url.startswith(("http://", "https://")):
                            paths.append(await self._download_image(url))
                        elif url.startswith("file://"):
                            # A requested image that can't be loaded must FAIL the
                            # request (matching the data:/http: branches, which raise
                            # on failure) — NOT be silently dropped, which would make
                            # the VLM confidently answer about an image it never saw.
                            file_path = confine_local_media(
                                url[7:]
                            )  # raises ValueError if blocked
                            if not os.path.exists(file_path):
                                raise ValueError(
                                    f"image file:// path does not exist: {file_path}"
                                )
                            paths.append(file_path)
                        elif url and os.path.exists(url):
                            # bare-path access is gated by YUNSHU_MEDIA_DIR.
                            paths.append(confine_local_media(url))  # raises if blocked
                        else:
                            # an image_url routed to the VLM that resolves to
                            # NOTHING — empty url, a non-image data: mime
                            # (data:application/...), or an unknown scheme — must fail
                            # loud, not be silently dropped. A silent drop both makes the
                            # model hallucinate about an image it never saw AND shifts the
                            # surviving placeholders to the wrong positions in document
                            # order (it grounds image B's pixels at image A's text slot).
                            raise ValueError(
                                f"unsupported or unloadable image_url: {url!r}"
                            )
        # Validate: some models only support single image input
        if len(paths) > 1 and self._config:
            model_type = self._config.get("model_type", "")
            if model_type in registry.collect("single_image_only_types"):
                logger.warning(
                    f"Model type '{model_type}' only supports single image, "
                    f"got {len(paths)} — using the newest image only"
                )
                paths = paths[-1:]
        return paths

    # ── Image Hash ──

    # ── Audio Extraction ──

    @property
    def audio_input(self) -> str | None:
        """How this engine takes audio, from what the checkpoint declares: ``all`` clips of a conversation, only
        the ``last`` (its processor takes one per prompt), or None (it cannot hear)."""
        processor = getattr(self, "_processor", None)
        if (
            getattr(self, "_has_audio", False) is not True
            or processor is None
            or getattr(self, "_media_refusal", None)
        ):
            return None
        many = getattr(processor, "supports_multiple_audio", False) is True
        return "all" if many else "last"

    def audio_tokens(self, seconds: float) -> int:
        """Prompt tokens a clip of ``seconds`` takes, by what the loaded processor declares: its own count, a
        duration per token (capped where it cuts a clip), or its convolution geometry over 100 mel frames a
        second. A processor that says none of these is counted at 25 a second, the densest one served."""
        processor = getattr(self, "_processor", None)
        own = getattr(processor, "audio_tokens", None)
        if callable(own):
            return int(own(int(seconds * 16000)))
        per = getattr(processor, "audio_ms_per_token", None)
        if isinstance(per, int | float) and per > 0:
            count = math.ceil(seconds * 1000 / per)
            most = getattr(processor, "audio_seq_length", None)
            return min(count, most) if isinstance(most, int) else count
        module = sys.modules.get(type(processor).__module__)
        lengths = getattr(module, "_get_feat_extract_output_lengths", None)
        if callable(lengths):
            return int(lengths(int(seconds * 100)))
        return math.ceil(seconds * 25)

    def _audio_arg(self, audio_paths: list[str]):
        """Convert audio file PATHS into loaded float32 sample arrays.

        mlx_vlm's `process_inputs` passes the `audio` argument straight to the
        model processor without loading it, so handing it a path string makes
        Qwen3-Omni (and other audio VLMs) try to treat the path as samples →
        "could not convert string to float: '/…/tmp.wav'". We must pre-load the
        path into an ndarray via mlx_vlm.load_audio at the model's sample rate.
        (2nd-pass live fix.)

        Always returns a LIST of arrays — even for a single audio. mlx_vlm's
        stream_generate does ``audio = audio or None``, which raises "truth value
        of an array is ambiguous" on a bare multi-element ndarray (hit on NVIDIA
        Nemotron-Omni). A list is truthy regardless of contents, and the
        multi-audio path already returned a list, so single-element-list is the
        uniform, processor-friendly form (verified: Nemotron-Omni then perceives
        the audio instead of reporting "no auditory input").
        """
        from mlx_vlm.utils import load_audio

        sr = 16000
        fe = getattr(self._processor, "feature_extractor", None)
        if fe is not None and getattr(fe, "sampling_rate", None):
            sr = int(fe.sampling_rate)
        elif getattr(self._processor, "audio_sampling_rate", None):
            # Some omni-input processors (e.g. NVIDIA nemotron_h_nano_omni) store
            # the audio rate directly on the processor, not under feature_extractor.
            sr = int(self._processor.audio_sampling_rate)
        return [load_audio(p, sr) for p in audio_paths]

    async def _extract_audio(self, messages: list[dict]) -> list[str]:
        """Extract audio file paths from OpenAI-format message content parts.

        Supports:
        - {"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}
        - {"type": "audio_url", "audio_url": {"url": "file://..."}}
        """
        paths = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type", "")
                    if ptype == "input_audio":
                        ia = part.get("input_audio", {})
                        data = ia.get("data")
                        fmt = ia.get("format", "wav")
                        if data:
                            paths.append(await self._save_base64_audio(data, fmt))
                        else:
                            # fail-loud (see file:// note below). An input_audio
                            # part with no data was routed here but would be silently
                            # dropped → placeholder/feature desync → masked_scatter crash.
                            raise ValueError("input_audio content part has no 'data'")
                    elif ptype == "audio_url":
                        url = part.get("audio_url", {}).get("url", "")
                        if url.startswith("data:audio"):
                            if "," not in url:
                                raise ValueError(
                                    "malformed data:audio URL (no payload separator)"
                                )
                            header, data = url.split(",", 1)
                            # a subtype-less data:audio URL (data:audio;base64,… or
                            # data:audio,…) has no '/' in the header, so header.split("/")[1]
                            # raised IndexError → opaque 500. Default the format (fixed
                            # this on the image sibling but not here). Mirror that.
                            _hp = header.split("/", 1)
                            fmt = _hp[1].split(";")[0] if len(_hp) > 1 else "wav"
                            paths.append(await self._save_base64_audio(data, fmt))
                        elif url.startswith("file://"):
                            # a requested audio that can't be loaded must
                            # FAIL the request, not be silently dropped. _build_vlm_messages
                            # emits one {"type":"audio"} placeholder PER audio part
                            # unconditionally, so dropping a part here desyncs the
                            # placeholder/feature counts → mlx_vlm masked_scatter crash
                            # ("tokens N, features N-1"). Mirror the image file:// branch.
                            path = confine_local_media(
                                url[7:]
                            )  # raises ValueError if blocked
                            if not os.path.exists(path):
                                raise ValueError(
                                    f"audio file:// path does not exist: {path}"
                                )
                            paths.append(path)
                        elif os.path.exists(url):
                            paths.append(confine_local_media(url))  # raises if blocked
                        else:
                            # http(s):// audio download is not supported and an
                            # empty/unknown-scheme audio_url must not be silently dropped
                            # (the desync the file:// branch above guards against —
                            # but only for file://). Fail loud for the sibling schemes.
                            raise ValueError(
                                f"unsupported or unloadable audio_url: {url!r}"
                            )
        return paths

    async def _save_base64_audio(self, data: str, fmt: str = "wav") -> str:
        # normalize the MIME subtype to a canonical file extension BEFORE the
        # allowlist. The decode path (mlx_audio → miniaudio.get_file_info) dispatches on
        # the file SUFFIX, so a data:audio/mpeg URL (fmt="mpeg") that fell through to the
        # ".wav" fallback wrote MP3 bytes into a .wav file → miniaudio DecodeError → the
        # audio was lost for the single most common compressed format. (PIL/ffmpeg sniff
        # content, so image/video are unaffected — only this path trusts the suffix.)
        _AUDIO_MIME_TO_EXT = {
            "mpeg": "mp3",
            "mpeg3": "mp3",
            "x-mpeg": "mp3",
            "mp3": "mp3",
            "wav": "wav",
            "wave": "wav",
            "x-wav": "wav",
            "vnd.wave": "wav",
            "vnd.wav": "wav",
            "flac": "flac",
            "x-flac": "flac",
            "ogg": "ogg",
            "x-ogg": "ogg",
            "vorbis": "ogg",
            "pcm": "pcm",
            "l16": "pcm",
        }
        _norm = _AUDIO_MIME_TO_EXT.get(
            (fmt or "").lower().strip(), (fmt or "").lower().strip()
        )
        ext = _norm if _norm in ("wav", "mp3", "ogg", "flac", "pcm") else "wav"
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        self._register_temp_file(tmp.name)  # a cancelled await still cleans up

        def _sync_decode_write() -> None:
            # MB-size base64 decode + write blocks event loop;
            # move to executor.
            try:
                tmp.write(decode_base64(data))
                tmp.close()
            except Exception:
                tmp.close()
                with contextlib.suppress(OSError):
                    os.unlink(tmp.name)
                raise

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_decode_write)
        return tmp.name

    async def _save_base64_image(self, data_url: str) -> str:
        if "," not in data_url:
            raise ValueError("malformed data: URL (no base64 payload separator)")
        header, data = data_url.split(",", 1)
        # a subtype-less data URL (e.g. `data:image;base64,...`) has no `/` in the
        # header, so header.split("/")[1] raised IndexError → a generic 500 instead of a clean
        # client error. Default the extension when the MIME subtype is absent.
        _mime = header.split("/", 1)
        ext = _mime[1].split(";")[0] if len(_mime) > 1 else "png"
        ext = ext if ext in ("png", "jpg", "jpeg", "webp", "gif") else "png"
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        self._register_temp_file(tmp.name)  # a cancelled await still cleans up

        def _sync_decode_write() -> None:
            # offload sync I/O off the event loop.
            try:
                tmp.write(decode_base64(data))
                tmp.close()
            except Exception:
                tmp.close()
                with contextlib.suppress(OSError):
                    os.unlink(tmp.name)
                raise

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_decode_write)
        return tmp.name

    async def _download_video(self, url: str) -> str:
        """Bounded, DNS-pinned HTTP video fetch; redirects pass the same SSRF guard."""
        await _resolve_media_target(url)
        from urllib.parse import urlsplit

        ext = Path(urlsplit(url).path).suffix.lower()
        if ext not in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
            ext = ".mp4"
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115
            suffix=ext, dir=private_media_dir(), delete=False
        )
        tmp.close()
        self._register_temp_file(tmp.name)
        try:
            await netguard.download_to_file(
                url,
                tmp.name,
                max_bytes=settings.get("YUNSHU_MEDIA_MAX_VIDEO_BYTES"),
                timeout=60,
                allow_private=False,
                verify=True,
                headers={"User-Agent": "Yunshu/1.0"},
            )
        except Exception as exc:
            raise ValueError(f"Cannot download video: {exc}") from exc
        return tmp.name

    async def _download_image(self, url: str) -> str:
        """Download an image from HTTP/HTTPS URL to a temp file."""

        # SSRF validation up front (the download re-resolves, checks and pins every hop)
        await _resolve_media_target(url)

        ext = url.rsplit(".", 1)[-1].lower() if "." in url.split("?")[0] else "png"
        ext = ext if ext in ("png", "jpg", "jpeg", "webp", "gif") else "png"

        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        tmp.close()  # Close FD immediately — urlretrieve writes by path, not handle
        # Register temp file eagerly so cleanup happens even if download fails
        self._register_temp_file(tmp.name)

        # httpx through netguard.download_to_file: DNS resolved once per hop, checked and
        # pinned (Host/SNI keep the name), redirects re-checked, one total deadline, and a byte
        # cap enforced up front (Content-Length) and while streaming. "size limit" in the message
        # lets the outer handler skip the insecure-SSL retry (no re-download).
        async def _download(verify: bool) -> None:
            await netguard.download_to_file(
                url,
                tmp.name,
                max_bytes=settings.get("YUNSHU_MEDIA_MAX_IMAGE_BYTES"),
                timeout=30,
                allow_private=False,
                verify=verify,
                headers={"User-Agent": "Yunshu/1.0"},
            )

        try:
            await _download(True)
        except Exception as e:
            # a size-limit violation is final — don't fall through to the insecure-
            # SSL retry (which would re-download the oversized body). Map straight to a clean
            # error (→ 400/413 at the gateway).
            if "size limit" in str(e):
                logger.warning(f"Rejected oversized remote image from {url}: {e}")
                raise ValueError(str(e)) from e
            if "SSRF blocked" in str(e):
                raise ValueError(str(e)) from e
            # Insecure SSL fallback is a MITM vector — only enable when the
            # operator explicitly opts in via YUNSHU_MEDIA_INSECURE_SSL=true.
            _insecure_ok = settings.get_bool("YUNSHU_MEDIA_INSECURE_SSL")
            if not _insecure_ok:
                logger.warning(f"Failed to download image from {url}: {e}")
                raise ValueError(f"Cannot download image: {e}") from e
            logger.warning(
                "image download SSL verification failed; retrying with verification "
                "disabled because YUNSHU_MEDIA_INSECURE_SSL is set (insecure)"
            )
            try:
                await _download(False)
            except Exception as e2:
                logger.warning(f"Failed to download image from {url}: {e2}")
                raise ValueError(f"Cannot download image: {e2}") from e2
        return tmp.name

    def _register_temp_file(self, path: str) -> None:
        """Register a temp file/dir for cleanup: into the global registry (stop() sweep)
        AND the current request's ContextVar list (identity-exact per-request cleanup)."""
        with self._temp_files_lock:
            if self._temp_files is None:
                self._temp_files = []
            self._temp_files.append(path)
        _rl = _request_temp_files.get()
        if _rl is not None:
            _rl.append(path)

    def _cleanup_temp_files(self, files: list[str] | None = None) -> None:
        if files is not None:
            targets = files
        else:
            with self._temp_files_lock:
                targets = list(self._temp_files or [])
                self._temp_files = []
        if targets:
            for path in targets:
                try:
                    if os.path.isdir(path):
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        os.unlink(path)
                except OSError:
                    pass
            targets.clear()

    # ── Video Frame Extraction ──

    async def _extract_video_frames(
        self,
        messages: list[dict],
        fps: float = 1.0,
        max_frames: int = 8,
    ) -> list[str]:
        """Extract video frames from message content parts and return image paths.

        Supports:
        - {"type": "video_url", "video_url": {"url": "file://..."}}  (local file)
        - {"type": "video_url", "video_url": {"url": "data:video/..."}}  (base64)
        - {"type": "video_file", "video_file": {"file_id": "/path/to/video.mp4"}}

        Frames are extracted with OpenCV at the given fps, up to max_frames.
        """
        groups = await self._video_frame_groups(messages, fps, max_frames)
        return [f for g in groups for f in g.paths]

    async def _video_frame_groups(
        self, messages: list[dict], fps: float = 1.0, max_frames: int = 8
    ) -> list[FrameGroup]:
        """Each video part's frames as one ``FrameGroup`` (its JPEGs and when each was), in document order; at most
        ``max_frames`` frames in all (a later video is cut first)."""
        groups: list[FrameGroup] = []
        room = max_frames
        for vp in await self._video_file_paths(messages):
            group = await self._extract_frames_from_file(
                vp, fps=fps, max_frames=max_frames
            )
            paths = group.paths[: max(room, 0)]
            kept = dataclasses.replace(
                group, paths=paths, times=group.times[: len(paths)]
            )
            groups.append(kept)
            room -= len(paths)
        return groups

    async def _video_file_paths(self, messages: list[dict]) -> list[str]:
        """Local files of every video part in ``messages`` (data: URLs and downloads become temp files)."""
        video_paths: list[str] = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    # a REFERENCED video that can't be loaded must FAIL LOUD, not
                    # be silently dropped. Silently dropping it (the old behaviour for http
                    # video_url, and for rejected/nonexistent file://, bare-path, and
                    # file_id) made the model answer about a video it never saw — the exact
                    # hallucinate-on-silent-media-drop class that image+audio
                    # already guard against; video was the lone un-propagated sibling.
                    if part.get("type") == "video_url":
                        url = part.get("video_url", {}).get("url", "")
                        if url.startswith("data:video"):
                            # sibling: a subtype-less data:video URL
                            # (data:video;base64,… or data:video,…) has no '/' in the
                            # header, so header.split("/")[1] raised IndexError — and
                            # unlike the image/audio paths this becomes an UNCAUGHT
                            # IndexError (not a ValueError) at the gateway → opaque 500
                            # instead of a clean 400. Guard the comma + subtype split
                            # the same way fixed the image/audio siblings.
                            if "," not in url:
                                raise ValueError(
                                    "malformed data:video URL (no payload separator)"
                                )
                            header, data = url.split(",", 1)
                            _hp = header.split("/", 1)
                            ext = _hp[1].split(";")[0] if len(_hp) > 1 else "mp4"
                            ext = (
                                ext
                                if ext in ("mp4", "webm", "avi", "mov", "mkv")
                                else "mp4"
                            )
                            path = await self._save_base64_file(data, ext)
                            video_paths.append(path)
                        elif url.startswith("file://"):
                            path = confine_local_media(url[7:])  # raises on traversal
                            if not os.path.exists(path):
                                raise ValueError(f"video file not found: {url}")
                            video_paths.append(path)
                        elif url.startswith(("http://", "https://")):
                            path = await self._download_video(url)
                            video_paths.append(path)
                        elif url:
                            path = confine_local_media(url)  # raises on traversal
                            if not os.path.exists(path):
                                raise ValueError(f"video file not found: {url}")
                            video_paths.append(path)
                        else:
                            raise ValueError(
                                "video_url part present but its url is empty"
                            )
                    elif part.get("type") == "video_file":
                        fid = part.get("video_file", {}).get("file_id", "")
                        # SECURITY: contain to YUNSHU_MEDIA_DIR like every
                        # sibling media branch. Without this, file_id="/etc/passwd"
                        # (an absolute host path) bypassed the containment the
                        # video_url/file:// branches enforce → arbitrary file read.
                        if not fid:
                            raise ValueError(
                                "video_file part present but file_id is empty"
                            )
                        _vp = confine_local_media(fid)  # raises on traversal
                        if not os.path.exists(_vp):
                            raise ValueError(f"video file not found: {fid}")
                        video_paths.append(_vp)
        return video_paths

    @property
    def _video_native(self) -> bool:
        """Whether the processor takes whole videos (``pixel_values_videos`` + ``video_grid_thw``): the model has a
        video placeholder token and the processor a video processor. Other models get frames as images."""
        proc, model = getattr(self, "_processor", None), getattr(self, "_model", None)
        if (
            proc is None
            or model is None
            or getattr(proc, "video_processor", None) is None
        ):
            return False
        kind = (getattr(self, "_config", None) or {}).get("model_type")
        if registry.traits(kind).video_as_frames:
            return False
        cfg = getattr(model, "config", None)
        return any(
            getattr(cfg, name, None) is not None
            for name in ("video_token_index", "video_token_id")
        )

    def _native_video_for(self, messages: list[dict]) -> bool:
        """Whether ``messages``' videos go to the processor as videos. The model's embedding step takes one pixel
        stream (images or videos), so a request mixing images with a video keeps the video as frames."""
        if not self._video_native:
            return False
        has_video = has_image = False
        for m in messages:
            c = m.get("content")
            for p in c if isinstance(c, list) else ():
                kind = p.get("type") if isinstance(p, dict) else None
                has_video = has_video or kind in ("video_url", "video_file")
                has_image = has_image or kind == "image_url"
        return has_video and not has_image

    async def _with_video_sound(self, messages: list[dict]) -> list[dict]:
        """For a model that hears its videos, each video that has sound becomes pictures and sounds in turn, where it
        stood; every other video goes on as it was."""
        kind = (getattr(self, "_config", None) or {}).get("model_type")
        if not registry.traits(kind).video_with_sound:
            return messages
        loop = asyncio.get_running_loop()
        most = int(settings.get("YUNSHU_VIDEO_MAX_FRAMES") or 0)
        out = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                pieces: list = []
                for part in content:
                    heard = None
                    if isinstance(part, dict) and part.get("type") in (
                        "video_url",
                        "video_file",
                    ):
                        [path] = await self._video_file_paths([{"content": [part]}])
                        heard = await loop.run_in_executor(
                            None, video_sound.parts, path, most
                        )
                    pieces += heard if heard is not None else [part]
                message = {**message, "content": pieces}
            out.append(message)
        return out

    async def _resolve_videos(
        self, messages: list[dict], image_paths: list[str]
    ) -> list:
        """The request's videos. A natively supported video is decoded off the MLX thread into frames + metadata
        (a list of ``LoadedVideo``); any other video is turned into frame images appended to ``image_paths``
        (which then returns an empty list)."""
        if not self._native_video_for(messages):
            groups = await self._video_frame_groups(messages)
            if not groups:
                return []
            fallbacks.record(
                "video_frames_as_images",
                "the request mixes images with a video"
                if self._video_native
                else "this model's processor takes no whole videos",
            )
            # the frames go where their video part stands, among the images, in document order: the media then
            # precedes the text after it, so a repeated prompt hits the prefix cache
            images, frames = iter(list(image_paths)), iter(groups)
            merged: list[str] = []
            for msg in messages:
                content = msg.get("content")
                for part in content if isinstance(content, list) else ():
                    kind = part.get("type") if isinstance(part, dict) else None
                    if kind == "image_url":
                        path = next(images, None)
                        if path is not None:
                            merged.append(path)
                    elif kind in ("video_url", "video_file"):
                        group = next(frames, None)
                        merged.extend(group.paths if group is not None else ())
            image_paths[:] = merged
            return groups
        paths = await self._video_file_paths(messages)
        loop = asyncio.get_running_loop()
        # The decoded-byte bound is this request's, not one clip's: three clips each taking all of it would hold
        # three times it before the processor saw a frame (SPEC-144). Each clip gets an equal share, and a share
        # of one frame at least, so a long clip beside short ones is the one that gives way.
        share = max(1, decode_budget_bytes() // max(1, len(paths)))

        def one(path: str):
            return load_video_file(self._processor, path, budget_bytes=share)

        loaded = [await loop.run_in_executor(None, one, p) for p in paths]
        engagement.count("video_native", len(loaded))
        return loaded

    async def _extract_frames_from_file(
        self,
        video_path: str,
        fps: float = 1.0,
        max_frames: int = 8,
    ) -> FrameGroup:
        """Up to `max_frames` JPEG frames of one clip, about `fps` per second (OpenCV), and when each of them was."""
        tmpdir = tempfile.mkdtemp(prefix="yunshu_video_", dir=private_media_dir())
        # LEAK fix: eager-register tmpdir into _temp_files BEFORE
        # the await call so asyncio.CancelledError from a client disconnect
        # mid-extract doesn't orphan a directory full of frames on disk.
        self._register_temp_file(tmpdir)
        loop = asyncio.get_running_loop()

        def _frames() -> list[str]:
            return sorted(
                os.path.join(tmpdir, f)
                for f in os.listdir(tmpdir)
                if f.startswith("frame_") and f.endswith(".jpg")
            )

        times: tuple[float, ...] = await loop.run_in_executor(
            None,
            self._sampled_frames,
            video_path,
            tmpdir,
            getattr(self, "_processor", None),
            fps,
            max_frames,
        )
        frames = _frames()
        if not frames:
            import shutil

            shutil.rmtree(tmpdir, ignore_errors=True)
            # fail loud like every media input: a video the model never saw must not be answered
            raise ValueError(
                "could not read any frames from the video (check the file)"
            )
        # tmpdir was already eagerly registered above; don't append it a
        # second time (was a double entry in _temp_files).
        return FrameGroup(
            count=len(frames),
            times=times[: len(frames)],
            paths=tuple(frames),
        )

    @staticmethod
    def _sampled_frames(
        video_path: str,
        tmpdir: str,
        processor: Any,
        fps: float,
        max_frames: int,
    ) -> tuple[float, ...]:
        """Write up to `max_frames` JPEG frames of one clip, **spread over its whole length**.

        The reader this replaces took every ``src_fps / fps``-th frame from the START of the clip and stopped at
        `max_frames`, so a ten-minute clip was answered from its first eight seconds and a question about minute
        nine was answered from minute none (SPEC-144, B-420). mlx-vlm's own rule spaces its frames over the clip
        and reports which source frames they were; the frames of a request's videos are chosen the same way as
        the frames of a video the processor takes whole. Returns when each frame written was, in the clip.
        """
        import cv2

        loaded = load_video_file(processor, video_path, fps=fps, max_frames=max_frames)
        for i, frame in enumerate(loaded.frames):
            cv2.imwrite(
                os.path.join(tmpdir, f"frame_{i + 1:04d}.jpg"),
                cv2.cvtColor(frame.transpose(1, 2, 0), cv2.COLOR_RGB2BGR),
            )
        return frame_times(loaded)

    async def _save_base64_file(self, data: str, ext: str = "mp4") -> str:
        """Save base64-encoded data to a temp file."""
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        self._register_temp_file(tmp.name)  # a cancelled await still cleans up

        def _sync_decode_write() -> None:
            # offload sync decode+write off the event loop.
            try:
                tmp.write(decode_base64(data))
                tmp.close()
            except Exception:
                tmp.close()
                with contextlib.suppress(OSError):
                    os.unlink(tmp.name)
                raise

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_decode_write)
        return tmp.name
