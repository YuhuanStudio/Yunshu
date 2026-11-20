"""``modality``: the non-chat engines (embeddings, rerank, speech in/out, OCR) checked on their own wire evidence.

Each mode needs a model of that kind served (the cell ``requires`` the matching trait). Evidence is independent of
the engine's own scoring: embeddings are compared against each other (a paraphrase is nearer than an unrelated text,
a batch equals single requests, ``dimensions`` truncates a prefix), rerank must put the relevant document first, TTS
must return a real PCM WAV whose length grows with the text, ASR must recover the words of audio synthesised by the
operating system's own voice (``say``; a missing ``say`` is INFRA, never a pass), and OCR must read text drawn by
PIL. Image generation (``image``) must return a PNG of the requested size that is not blank, reproducible per seed,
steered by its prompt (``contrast``), and refuse a bogus response_format; ``roundtrip`` runs TTS into ASR (or a VoiceDesign
pair, ``check = "voice_pair"``) and judges the words that come back or the audio that differs.

    [cell.embeddings_geometry]
    kind = "modality"
    mode = "embeddings"
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, cast

from ..spec import Cell
from . import Ctx, Fail, Outcome, register

MODES = ("embeddings", "scoring", "rerank", "tts", "asr", "ocr", "image", "roundtrip")
PHRASE = "The quick brown fox jumps over the lazy dog near the old stone bridge."
ROUNDTRIP_PHRASES = [
    "The quick brown fox jumps over the lazy dog.",
    "Paris is the capital of France and Tokyo is the capital of Japan.",
]
RED_PROMPT = "a solid bright red apple filling the frame, vivid scarlet red"
GREEN_PROMPT = "a lush deep green forest of leaves, vivid emerald green"


def validate(cell: Cell) -> None:
    mode = cell.params.get("mode")
    if mode not in MODES:
        raise ValueError(f"modality mode must be one of {MODES}")
    if mode == "image":
        size = str(cell.params.get("size", "512x512")).lower().split("x")
        if len(size) != 2 or not all(s.isdigit() and int(s) >= 64 for s in size):
            raise ValueError("image size is WIDTHxHEIGHT with both sides >= 64")
        if int(cell.params.get("steps", 8)) < 1:
            raise ValueError("image steps must be >= 1")
    if mode == "roundtrip" and cell.params.get("check", "asr") not in (
        "asr",
        "voice_pair",
    ):
        raise ValueError("roundtrip check is 'asr' or 'voice_pair'")
    if mode == "roundtrip" and cell.params.get("check") == "voice_pair":
        pair = cell.params.get("instructs")
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(p, str) and p for p in pair)
        ):
            raise ValueError(
                "voice_pair needs instructs: two distinct voice descriptions"
            )


def _cos(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return (
        sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb) if na and nb else 0.0
    )


def _post(ctx: Ctx, path: str, **kw):
    r = ctx.client.post(path, timeout=600, **kw)
    if r.status_code != 200:
        raise Fail(f"POST {path} -> {r.status_code}: {r.text[:200]}")
    return r


def _embed(ctx: Ctx, inputs: list[str], **extra) -> list[list[float]]:
    j = _post(
        ctx,
        "/v1/embeddings",
        json={"model": ctx.vars["model"], "input": inputs, **extra},
    ).json()
    rows = sorted(j.get("data") or [], key=lambda d: d.get("index", 0))
    if len(rows) != len(inputs):
        raise Fail(f"{len(inputs)} inputs returned {len(rows)} embeddings")
    out = [r.get("embedding") for r in rows]
    if any(not isinstance(v, list) or not v for v in out):
        raise Fail("an embedding is not a non-empty float list")
    if any(not math.isfinite(x) for v in out for x in v):
        raise Fail("an embedding holds NaN or Inf")
    if not (j.get("usage") or {}).get("prompt_tokens"):
        raise Fail(f"usage.prompt_tokens is missing or 0: {j.get('usage')}")
    return out


def _embeddings(cell: Cell, ctx: Ctx) -> Outcome:
    a, b, c = (
        "How do I reset a forgotten password on my account?",
        "I forgot my login password; what steps recover the account?",
        "The harbor lighthouse was painted white in the spring of 1932.",
    )
    va, vb, vc = _embed(ctx, [a, b, c])
    bad: list[str] = []
    if len({len(va), len(vb), len(vc)}) != 1:
        bad.append("embeddings of one batch differ in length")
    if _cos(va, vb) <= _cos(va, vc):
        bad.append(
            f"a paraphrase (cos {_cos(va, vb):.3f}) is not nearer than an unrelated text (cos {_cos(va, vc):.3f})"
        )
    if _cos(va, vb) - _cos(va, vc) < 0.05:
        bad.append(
            f"the paraphrase margin over the unrelated text is {_cos(va, vb) - _cos(va, vc):.3f}, under 0.05"
        )
    if abs(math.sqrt(sum(x * x for x in va)) - 1.0) > 0.02:
        bad.append(
            f"the embedding is not unit length (norm {math.sqrt(sum(x * x for x in va)):.3f})"
        )
    single = _embed(ctx, [a])[0]
    ollama = _post(
        ctx, "/api/embed", json={"model": ctx.vars["model"], "input": [a]}
    ).json().get("embeddings") or [[]]
    if len(ollama[0]) != len(single) or _cos(ollama[0], single) < 0.999:
        bad.append("/api/embed differs from /v1/embeddings for the same text")
    drift = 1 - _cos(single, va)
    if drift > 1e-3:
        bad.append(
            f"the embedding of a text differs between a batch and a single request (1 - cos = {drift:.2e})"
        )
    dim = len(va)
    trunc = None
    if dim >= 128:
        r = ctx.client.post(
            "/v1/embeddings",
            json={"model": ctx.vars["model"], "input": [a], "dimensions": 64},
            timeout=600,
        )
        if r.status_code == 200:
            t = r.json()["data"][0]["embedding"]
            trunc = len(t)
            if len(t) != 64:
                bad.append(f"dimensions=64 returned {len(t)} floats")
            elif abs(math.sqrt(sum(x * x for x in t)) - 1.0) > 0.02:
                bad.append(
                    f"the truncated embedding is not L2-normalized (norm {math.sqrt(sum(x * x for x in t)):.3f})"
                )
            elif _cos(t, va[:64]) < 0.99:
                bad.append(
                    f"the truncated embedding is not the prefix of the full one (cos {_cos(t, va[:64]):.3f})"
                )
        elif r.status_code < 400 or r.status_code >= 500:
            bad.append(f"dimensions=64 -> {r.status_code}")
    rb = ctx.client.post(
        "/v1/embeddings",
        json={"model": ctx.vars["model"], "input": a, "encoding_format": "base64"},
        timeout=600,
    )
    if rb.status_code != 200:
        bad.append(f"encoding_format=base64 -> {rb.status_code}")
    else:
        raw = base64.b64decode(rb.json()["data"][0]["embedding"])
        floats = list(struct.unpack(f"<{len(raw) // 4}f", raw))
        if len(floats) != dim or _cos(floats, va) < 0.999:
            bad.append(
                f"the base64 embedding ({len(floats)} floats) is not the float one ({dim})"
            )
    over = ctx.client.post(
        "/v1/embeddings",
        json={"model": ctx.vars["model"], "input": [a], "dimensions": dim * 4 + 7},
        timeout=600,
    )
    if over.status_code >= 500:
        bad.append(
            f"dimensions larger than the model's {dim} -> {over.status_code} (must be a 4xx or clamped)"
        )
    elif over.status_code == 200 and len(over.json()["data"][0]["embedding"]) > dim:
        bad.append(
            "dimensions larger than the model's returned more floats than the model has"
        )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={
            "dim": dim,
            "truncated_dim": trunc,
            "paraphrase_cos": round(_cos(va, vb), 4),
            "unrelated_cos": round(_cos(va, vc), 4),
        },
        metrics=[
            {
                "name": "batch_vs_single_drift",
                "value": drift,
                "unit": "1-cos",
                "kind": "identity",
            }
        ],
    )


def _scoring(cell: Cell, ctx: Ctx) -> Outcome:
    m = ctx.vars["model"]
    sims = []
    for t2 in ("a feline on a rug", "quarterly tax filing deadlines"):
        j = _post(
            ctx,
            "/v1/score",
            json={"model": m, "text_1": "a cat on a mat", "text_2": t2},
        ).json()
        sc = (j.get("data") or [{}])[0].get("score")
        if not isinstance(sc, (int, float)) or not math.isfinite(sc):
            raise Fail(f"/v1/score returned no numeric score: {j}")
        sims.append(sc)
    bad = []
    if sims[0] <= sims[1]:
        bad.append(
            f"the paraphrase scores {sims[0]:.3f}, not above the unrelated text's {sims[1]:.3f}"
        )
    labels = ["positive", "negative"]
    j = _post(
        ctx,
        "/v1/classify",
        json={
            "model": m,
            "input": "I loved it, this is wonderful and delightful!",
            "labels": labels,
        },
    ).json()
    rows = j.get("data") or j.get("results") or []
    top = None
    if rows:
        row = rows[0]
        scores = row.get("scores") or row.get("probs") or row.get("probabilities")
        if isinstance(scores, dict):
            top = max(scores, key=cast("Any", scores.get))
        elif isinstance(scores, list) and len(scores) == len(labels):
            top = labels[max(range(len(labels)), key=lambda i: scores[i])]
        else:
            top = row.get("label")
    if top != "positive":
        bad.append(
            f"/v1/classify put {top!r} on top for a clearly positive text: {str(j)[:160]}"
        )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={
            "paraphrase_score": round(sims[0], 4),
            "unrelated_score": round(sims[1], 4),
        }
    )


def _rerank(cell: Cell, ctx: Ctx) -> Outcome:
    docs = [
        "Bananas are rich in potassium and grow in tropical climates.",
        "To renew a passport, submit the application form and two photographs to the consulate.",
        "The Pacific Ocean is the largest and deepest of Earth's oceans.",
    ]
    j = _post(
        ctx,
        "/v1/rerank",
        json={
            "model": ctx.vars["model"],
            "query": "How do I renew my passport?",
            "documents": docs,
        },
    ).json()
    res = j.get("results") or []
    if len(res) != len(docs):
        raise Fail(f"{len(docs)} documents returned {len(res)} results")
    scores = [r.get("relevance_score") for r in res]
    if any(not isinstance(s, (int, float)) or not math.isfinite(s) for s in scores):
        raise Fail(f"relevance scores are not finite numbers: {scores}")
    if scores != sorted(scores, reverse=True):
        raise Fail(f"results are not sorted by relevance: {scores}")
    if res[0].get("index") != 1:
        raise Fail(
            f"the passport document is not first: order {[r.get('index') for r in res]}"
        )
    sc = _post(
        ctx,
        "/v1/score",
        json={
            "model": ctx.vars["model"],
            "text_1": "How do I renew my passport?",
            "text_2": docs,
        },
    ).json()
    by_score = [
        r["index"]
        for r in sorted(sc.get("data") or [], key=lambda r: r["score"], reverse=True)
    ]
    if by_score != [r.get("index") for r in res]:
        raise Fail(
            f"/v1/rerank ranks {[r.get('index') for r in res]} but /v1/score orders the same pairs {by_score}"
        )
    return Outcome(
        evidence={"order": [r.get("index") for r in res], "top_score": scores[0]}
    )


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
        _post(ctx, "/v1/audio/speech", json={**body, "input": "Hello there."}).content
    )
    long = _wav_seconds(
        _post(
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
        r = _post(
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


def _ocr(cell: Cell, ctx: Ctx) -> Outcome:
    from PIL import Image, ImageDraw, ImageFont

    lines = ["INVOICE 48213", "Total due: 1,275 EUR", "Pay before 2026-12-31"]
    img = Image.new("RGB", (900, 260), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 48)
    except OSError:
        font = ImageFont.load_default(size=48)
    for i, ln in enumerate(lines):
        draw.text((30, 20 + 75 * i), ln, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    r = _post(
        ctx,
        "/v1/ocr",
        data={"model": ctx.vars["model"]},
        files={"file": ("page.png", buf.getvalue(), "image/png")},
    )
    text = r.json().get("text", "")
    squashed = re.sub(r"[\s,]", "", text).lower()
    missing = [t for t in ("48213", "1275", "2026-12-31") if t not in squashed]
    if missing:
        raise Fail(f"the OCR text lacks {missing}: {text[:160]!r}")
    words = [
        w for ln in lines for w in re.findall(r"[\w-]+", ln.lower().replace(",", ""))
    ]
    heard = [w for w in words if w in re.sub(r"[,]", "", text.lower())]
    if len(heard) / len(words) < 0.8:
        raise Fail(
            f"only {len(heard)} of {len(words)} drawn words were read back: {text[:160]!r}"
        )
    usage = r.json().get("usage") or {}
    if usage.get("prompt_tokens", 1) <= 0:
        raise Fail(
            f"an image was read but usage.prompt_tokens is {usage.get('prompt_tokens')}"
        )
    return Outcome(
        evidence={"chars": len(text), "words_read": f"{len(heard)}/{len(words)}"}
    )


def _png_image(ctx: Ctx, prompt: str, size: str, steps: int, seed: int):
    """One generation through the route: the decoded RGB image of ``data[0].b64_json`` (a PNG, the requested size)."""
    import binascii

    from PIL import Image

    j = _post(
        ctx,
        "/v1/images/generations",
        json={
            "model": ctx.vars["model"],
            "prompt": prompt,
            "size": size,
            "num_inference_steps": steps,
            "seed": seed,
            "response_format": "b64_json",
        },
    ).json()
    rows = j.get("data") or []
    b64 = rows[0].get("b64_json") if rows and isinstance(rows[0], dict) else None
    if not b64:
        raise Fail(f"the answer has no data[0].b64_json: {str(j)[:160]}")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise Fail(f"b64_json is not base64: {e}") from None
    try:
        im = Image.open(io.BytesIO(raw))
        fmt = im.format
        im.load()
    except Exception as e:  # noqa: BLE001 - any decode failure is the same verdict: not an image
        raise Fail(f"b64_json is not an image: {e}") from None
    if fmt != "PNG":
        raise Fail(f"the image is {fmt}, not PNG")
    return im.convert("RGB")


def _pixel_sha(im) -> str:
    """Digest of the decoded pixels (the PNG bytes are not the image: the same pixels always compare equal)."""
    return hashlib.sha256(im.tobytes()).hexdigest()


def _image(cell: Cell, ctx: Ctx) -> Outcome:
    """Image generation: a PNG of the requested size that is not blank, the same seed gives the same pixels, another
    seed gives other pixels, a bogus response_format is a 4xx, and (``contrast``) the prompt steers the colour."""
    from PIL import ImageStat

    size = str(cell.params.get("size", "512x512")).lower()
    w, h = (int(x) for x in size.split("x"))
    steps = int(cell.params.get("steps", 8))
    prompt = str(cell.params.get("prompt", "a vivid red apple on a white table"))
    min_var = float(cell.params.get("min_var", 100))
    seed = int(cell.params.get("seed", 7))
    bad: list[str] = []

    im = _png_image(ctx, prompt, size, steps, seed)
    if im.size != (w, h):
        raise Fail(f"asked for {w}x{h}, got {im.size[0]}x{im.size[1]}")
    variance = sum(ImageStat.Stat(im).var) / 3
    if variance <= min_var:
        raise Fail(
            f"the image is blank or flat (mean channel variance {variance:.1f} <= {min_var:g})"
        )
    digest = _pixel_sha(im)
    again = _pixel_sha(_png_image(ctx, prompt, size, steps, seed))
    if again != digest:
        bad.append(
            "the same seed gave different pixels (the seed does not make the output reproducible)"
        )
    other = _pixel_sha(_png_image(ctx, prompt, size, steps, seed + 1))
    if other == digest:
        bad.append(
            "another seed gave the same pixels (the seed does not reach the sampler)"
        )
    rb = ctx.client.post(
        "/v1/images/generations",
        json={"model": ctx.vars["model"], "prompt": "x", "response_format": "bogus"},
        timeout=600,
    )
    if not 400 <= rb.status_code < 500:
        bad.append(f"response_format=bogus -> {rb.status_code} (must be a 4xx)")
    evidence = {
        "size": size,
        "steps": steps,
        "variance": round(variance, 1),
        "sha": digest[:12],
    }
    if cell.params.get("contrast"):
        pair = {}
        for name, prompt in (("red", RED_PROMPT), ("green", GREEN_PROMPT)):
            img = _png_image(ctx, prompt, size, steps, seed)
            if img.size != (w, h):
                bad.append(
                    f"the {name} prompt's image is {img.size[0]}x{img.size[1]}, not {w}x{h}"
                )
            var = sum(ImageStat.Stat(img).var) / 3
            if var <= min_var:
                bad.append(
                    f"the {name} prompt's image is blank or flat (variance {var:.1f})"
                )
            pair[name] = ImageStat.Stat(img).mean
        red, green = pair["red"], pair["green"]
        if not (red[0] - red[1]) > (green[0] - green[1]):
            bad.append(
                f"the red prompt is not redder than the green prompt (R-G {red[0] - red[1]:+.0f} vs {green[0] - green[1]:+.0f})"
            )
        if not (green[1] - green[0]) > (red[1] - red[0]):
            bad.append(
                f"the green prompt is not greener than the red prompt (G-R {green[1] - green[0]:+.0f} vs {red[1] - red[0]:+.0f})"
            )
        evidence["rgb_red_prompt"] = [round(x) for x in red]
        evidence["rgb_green_prompt"] = [round(x) for x in green]
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence=evidence)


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
    wav = _post(ctx, "/v1/audio/speech", json=body).content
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
            _post(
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


def run(cell: Cell, ctx: Ctx) -> Outcome:
    return {
        "embeddings": _embeddings,
        "scoring": _scoring,
        "rerank": _rerank,
        "tts": _tts,
        "asr": _asr,
        "ocr": _ocr,
        "image": _image,
        "roundtrip": _roundtrip,
    }[cell.params["mode"]](cell, ctx)


register("modality", run, validate)
