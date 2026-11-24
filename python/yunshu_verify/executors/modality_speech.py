"""``modality`` modes for speech: TTS, ASR and the TTS-to-ASR / VoiceDesign round trips."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import cast

from ..spec import Cell
from . import Ctx, Fail, Outcome
from ._client import post_ok
from .modality_common import PHRASE, ROUNDTRIP_PHRASES


def _wav_seconds(data: bytes) -> float:
    if data[:4] != b"RIFF":
        raise Fail("the speech response is not a RIFF WAV")
    try:
        with wave.open(io.BytesIO(data)) as w:
            return cast("float", w.getnframes() / float(w.getframerate()))
    except (wave.Error, EOFError) as e:
        raise Fail(f"the speech response is not a readable PCM WAV: {e}") from None


def _first_voice(node) -> str | None:
    """The first voice the model card lists (``voices``: names, or objects with an id / name), searched at any depth."""
    if isinstance(node, dict):
        vs = node.get("voices")
        if isinstance(vs, list) and vs:
            v = vs[0]
            return (
                v
                if isinstance(v, str)
                else (v.get("id") or v.get("name") if isinstance(v, dict) else None)
            )
        for x in node.values():
            found = _first_voice(x)
            if found:
                return found
    elif isinstance(node, list):
        for x in node:
            found = _first_voice(x)
            if found:
                return found
    return None


def _tts(cell: Cell, ctx: Ctx) -> Outcome:
    body = {"model": ctx.vars["model"], "response_format": "wav"}
    if cell.params.get("instruct"):
        body["instruct"] = cell.params["instruct"]
    card = ctx.client.get(f"/v1/models/{ctx.vars['model']}")
    voice = _first_voice(card.json()) if card.status_code == 200 else None
    if voice:
        body["voice"] = voice
    short = _wav_seconds(
        post_ok(ctx, "/v1/audio/speech", json={**body, "input": "Hello there."}).content
    )
    long = _wav_seconds(
        post_ok(
            ctx, "/v1/audio/speech", json={**body, "input": PHRASE + " " + PHRASE}
        ).content
    )
    bad = []
    if short < 0.3:
        bad.append(f"a short sentence produced only {short:.2f} s of audio")
    if long <= short * 1.5:
        bad.append(
            f"a text four times longer produced {long:.2f} s against {short:.2f} s"
        )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={
            "voice": body.get("voice"),
            "short_s": round(short, 2),
            "long_s": round(long, 2),
        }
    )


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _say_voice(locale: str) -> list[str]:
    """``say`` arguments for the first installed voice of a locale (e.g. zh_CN); none installed is INFRA."""
    out = subprocess.run(
        ["say", "-v", "?"], capture_output=True, text=True, timeout=30
    ).stdout
    for line in out.splitlines():
        m = re.match(r"^(.*?)\s{2,}(\w\w_\w\w)\s", line)
        if m and m.group(2) == locale:
            return ["-v", m.group(1).strip()]
    raise RuntimeError(f"no macOS voice for {locale} is installed")


def _asr(cell: Cell, ctx: Ctx) -> Outcome:
    say = shutil.which("say")
    if not say:
        raise RuntimeError(
            "the macOS `say` command is missing: no speech fixture can be made"
        )
    phrase = cell.params.get("phrase", PHRASE)
    expect = cell.params.get(
        "expect"
    )  # content words the transcript must contain (any script)
    voice = _say_voice(cell.params["locale"]) if cell.params.get("locale") else []
    with tempfile.TemporaryDirectory(prefix="verify-asr-") as d:
        wav = Path(d) / "speech.wav"
        subprocess.run(
            [say, *voice, "-o", str(wav), "--data-format=LEI16@16000", phrase],
            check=True,
            timeout=60,
        )
        data = {"model": ctx.vars["model"], "response_format": "json"}
        if cell.params.get("language"):
            data["language"] = cell.params["language"]
        r = post_ok(
            ctx,
            "/v1/audio/transcriptions",
            data=data,
            files={"file": ("speech.wav", wav.read_bytes(), "audio/wav")},
        )
    text = r.json().get("text", "")
    if expect:
        hits = [w for w in expect if w in text]
        need = int(cell.params.get("min_hits", len(expect)))
        if len(hits) < need:
            raise Fail(
                f"{len(hits)} of {len(expect)} expected words came back (need {need}): {text[:160]!r}"
            )
        return Outcome(evidence={"hits": hits, "text": text[:120]})
    want = _words(phrase)
    overlap = len(want & _words(text)) / len(want)
    if overlap < float(cell.params.get("min_overlap", 0.8)):
        raise Fail(f"only {overlap:.0%} of the spoken words came back: {text[:160]!r}")
    return Outcome(evidence={"overlap": round(overlap, 3), "text": text[:120]})


def _speak(ctx: Ctx, text: str, instruct: str | None = None) -> bytes:
    """One TTS answer as WAV bytes (the served model; a voice from its card when it lists one)."""
    tts = (
        ctx.vars.get("multi_a") or ctx.vars["model"]
    )  # a multi-model session serves several ids; the primary is the speaker
    body = {"model": tts, "response_format": "wav", "input": text}
    if instruct:
        body["instruct"] = instruct
    card = ctx.client.get(f"/v1/models/{tts}")
    voice = _first_voice(card.json()) if card.status_code == 200 else None
    if voice:
        body["voice"] = voice
    wav = post_ok(ctx, "/v1/audio/speech", json=body).content
    _wav_seconds(wav)  # a RIFF PCM header, or Fail
    return cast("bytes", wav)


def _roundtrip(cell: Cell, ctx: Ctx) -> Outcome:
    if cell.params.get("check", "asr") == "voice_pair":
        return _voice_pair(cell, ctx)
    asr_model = cell.params.get("asr_model")
    if isinstance(asr_model, str) and asr_model.startswith(
        "${"
    ):  # ${multi_b}: the served id of the first extra model of a VERIFY_MODELS session
        asr_model = ctx.vars.get(asr_model[2:-1]) or asr_model
    if (
        asr_model
    ):  # the transcriber is another checkpoint: load it into this session first
        for mid in dict.fromkeys(
            [ctx.vars.get("multi_a") or ctx.vars["model"], asr_model]
        ):  # a multi-model server loads on request: the speaker too
            r = ctx.client.post("/v1/models/load", json={"model": mid}, timeout=900)
            if r.status_code != 200:
                raise Fail(
                    f"POST /v1/models/load {mid} -> {r.status_code}: {r.text[:200]}"
                )
    phrases = cell.params.get("phrases", ROUNDTRIP_PHRASES)
    instruct = cell.params.get("instruct", "a clear, neutral voice")
    min_overlap = float(cell.params.get("min_overlap", 0.8))
    bad, overlaps = [], []
    for ph in phrases:
        wav = _speak(ctx, ph, instruct)
        secs = _wav_seconds(wav)
        if secs < 0.3:
            bad.append(f"{ph[:30]!r}: only {secs:.2f} s of speech")
            continue
        data = {"model": asr_model or ctx.vars["model"], "response_format": "json"}
        text = (
            post_ok(
                ctx,
                "/v1/audio/transcriptions",
                data=data,
                files={"file": ("speech.wav", wav, "audio/wav")},
            )
            .json()
            .get("text", "")
        )
        want = _words(ph)
        ov = len(want & _words(text)) / len(want) if want else 0.0
        overlaps.append(round(ov, 3))
        if ov < min_overlap:
            bad.append(f"{ph[:30]!r}: {ov:.0%} of the words came back: {text[:120]!r}")
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence={"overlaps": overlaps, "asr_model": asr_model or "session"})


def _pcm16(wav: bytes) -> tuple[list[int], int]:
    from array import array

    try:
        with wave.open(io.BytesIO(wav)) as w:
            if w.getsampwidth() != 2:
                raise Fail(f"the speech is {w.getsampwidth() * 8}-bit, not 16-bit PCM")
            samples = array("h")
            samples.frombytes(w.readframes(w.getnframes()))
            return list(samples), w.getframerate()
    except (wave.Error, EOFError) as e:
        raise Fail(f"the speech response is not a readable PCM WAV: {e}") from None


def _voice_pair(cell: Cell, ctx: Ctx) -> Outcome:
    """VoiceDesign: the same text under two voice descriptions gives valid audio that differs (length or waveform)."""
    text = cell.params.get("text", "The quick brown fox jumps over the lazy dog.")
    a_desc, b_desc = cell.params["instructs"]
    pa, sra = _pcm16(_speak(ctx, text, a_desc))
    pb, _ = _pcm16(_speak(ctx, text, b_desc))
    if len(pa) <= sra * 0.3 or len(pb) <= sra * 0.3:
        raise Fail("a voice description gave under 0.3 s of audio")
    rms = [(sum(x * x for x in pcm) / len(pcm)) ** 0.5 for pcm in (pa, pb)]
    if min(rms) < float(
        cell.params.get("min_rms", 50)
    ):  # silence has a length too: it is not a voice
        raise Fail(
            f"a voice description gave silence (RMS {rms[0]:.1f} and {rms[1]:.1f} on int16)"
        )
    n = min(len(pa), len(pb))
    diff = (
        sum(abs(x - y) for x, y in zip(pa[:n], pb[:n], strict=False)) / n if n else 0.0
    )
    differs = abs(len(pa) - len(pb)) > sra * 0.05 or diff > float(
        cell.params.get("min_diff", 50)
    )
    if not differs:
        raise Fail(
            f"the two voice descriptions give the same audio (mean |diff| {diff:.1f}, lengths {len(pa)} and {len(pb)})"
        )
    return Outcome(
        evidence={
            "mean_abs_diff": round(diff, 1),
            "short_s": round(min(len(pa), len(pb)) / sra, 2),
        }
    )
