"""Golden capture for the CURRENT OmniEngine (MODV2 OMNI-1/2 gate, step 1).

Research-only. It reads OmniEngine's private ``_prev_text_ids`` to get the Thinker
token ids, which is why it must never ship in the served path.

Settings: the Thinker is greedy. mlx_vlm's ``generate_stream`` defaults
``thinker_temperature`` to 0.0 and OmniEngine never overrides it. The Talker
temperature is passed explicitly as 0.0.

Two-turn chats fold the history into ONE user turn through
``yunshu_gateway.routers.realtime._messages_to_omni_prompt``, the same way
production feeds omni. Single-turn prompts pass their raw text to
``OmniEngine.stream``.

Pure helpers (digest, document, compare) import no mlx, so the CPU unit test can
load this module. The engine and gateway imports happen inside ``capture``.

Usage::

    python scripts/research/omni_golden.py MODEL_PATH --image IMG --audio WAV --out golden.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
SAMPLE_DTYPE = "float32"
TURN_FIELDS = ("text_ids", "wav_sha256", "chunk_samples")

# Name, media needed, user turns. A chat entry has several turns; the single-turn
# entries use the media arguments.
PROMPTS: list[dict[str, Any]] = [
    {
        "name": "text",
        "media": (),
        "turns": ["Explain what a hash table is in two sentences."],
    },
    {
        "name": "text_image",
        "media": ("image",),
        "turns": ["What is shown in this picture?"],
    },
    {
        "name": "audio_in",
        "media": ("audio",),
        "turns": ["What is said in this recording?"],
    },
    {
        "name": "chat_a",
        "media": (),
        "turns": ["My name is Lin. Please remember it.", "What is my name?"],
    },
    {
        "name": "chat_b",
        "media": (),
        "turns": [
            "Name three colors.",
            "Pick the second one and explain why in one sentence.",
        ],
    },
]


def digest_audio(chunks: Any) -> dict[str, Any]:
    """Digest the audio chunks of one turn.

    ``chunks`` is an iterable of objects with ``.kind`` and ``.data``. Only
    ``kind == "audio"`` chunks count. ``data`` is a float32 mono array.
    The wav hash is sha256 over the concatenated float32 bytes, so the same
    audio split into different chunks hashes the same.
    """
    digest = hashlib.sha256()
    chunk_samples: list[int] = []
    for chunk in chunks:
        if chunk.kind != "audio":
            continue
        samples = np.ascontiguousarray(
            np.asarray(chunk.data, dtype=np.float32).reshape(-1)
        )
        digest.update(samples.tobytes())
        chunk_samples.append(int(samples.shape[0]))
    return {"wav_sha256": digest.hexdigest(), "chunk_samples": chunk_samples}


def reply_text(chunks: Any) -> str:
    """Concatenate the text chunks of one turn (the assistant reply)."""
    return "".join(str(c.data) for c in chunks if c.kind == "text")


def make_turn(text_ids: Any, chunks: Any) -> dict[str, Any]:
    """One turn of the golden: Thinker ids plus the audio digest."""
    return {"text_ids": [int(i) for i in text_ids], **digest_audio(chunks)}


def make_document(model_path: str, prompts: list[dict[str, Any]]) -> dict[str, Any]:
    """The JSON golden document. ``prompts`` is a list of ``{name, turns}``."""
    return {
        "schema": SCHEMA_VERSION,
        "model_path": model_path,
        "sample_dtype": SAMPLE_DTYPE,
        "prompts": prompts,
    }


def compare(golden_a: dict[str, Any], golden_b: dict[str, Any]) -> str | None:
    """Return the path of the first differing field, or None when equal.

    Walks prompts in order, then turns, then ``TURN_FIELDS``. ``model_path`` is
    not compared, because the driver run may use another path to the same model.
    """
    if golden_a.get("schema") != golden_b.get("schema"):
        return "schema"
    if golden_a.get("sample_dtype") != golden_b.get("sample_dtype"):
        return "sample_dtype"
    prompts_a = golden_a.get("prompts", [])
    prompts_b = golden_b.get("prompts", [])
    if len(prompts_a) != len(prompts_b):
        return "prompts"
    for i, (pa, pb) in enumerate(zip(prompts_a, prompts_b, strict=True)):
        if pa.get("name") != pb.get("name"):
            return f"prompts[{i}].name"
        turns_a = pa.get("turns", [])
        turns_b = pb.get("turns", [])
        if len(turns_a) != len(turns_b):
            return f"prompts[{i}].turns"
        for j, (ta, tb) in enumerate(zip(turns_a, turns_b, strict=True)):
            for field in TURN_FIELDS:
                if ta.get(field) != tb.get(field):
                    return f"prompts[{i}].turns[{j}].{field}"
    return None


def _missing_media(args: argparse.Namespace) -> list[str]:
    """The media kinds the module-level PROMPTS need but the CLI did not supply."""
    missing: list[str] = []
    for kind in ("image", "audio"):
        needed = any(kind in p["media"] for p in PROMPTS)
        if needed and getattr(args, kind) is None:
            missing.append(kind)
    return missing


async def _run_turn(
    engine: Any,
    text: str,
    image: str | None,
    audio: str | None,
) -> tuple[list[int], list[Any]]:
    """Run one stream and return (Thinker ids, chunks)."""
    chunks: list[Any] = []
    async for chunk in engine.stream(text, image_path=image, audio_path=audio):
        chunks.append(chunk)
    return list(engine._prev_text_ids), chunks


async def _capture_async(engine: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
    from yunshu_gateway.realtime.response_omni import _messages_to_omni_prompt

    results: list[dict[str, Any]] = []
    for index, entry in enumerate(PROMPTS):
        image = args.image if "image" in entry["media"] else None
        audio = args.audio if "audio" in entry["media"] else None
        turns: list[dict[str, Any]] = []
        if len(entry["turns"]) == 1:
            ids, chunks = await _run_turn(engine, entry["turns"][0], image, audio)
            turns.append(make_turn(ids, chunks))
            audio_count = sum(1 for c in chunks if c.kind == "audio")
            if index == 0 and audio_count == 0:
                print(
                    "first prompt produced no audio chunk; aborting golden capture",
                    file=sys.stderr,
                )
                sys.exit(3)
        else:
            messages: list[dict[str, Any]] = []
            for text in entry["turns"]:
                messages.append({"role": "user", "content": text})
                prompt = _messages_to_omni_prompt(messages)
                ids, chunks = await _run_turn(engine, prompt, None, None)
                turns.append(make_turn(ids, chunks))
                messages.append({"role": "assistant", "content": reply_text(chunks)})
        results.append({"name": entry["name"], "turns": turns})
        print(f"captured {entry['name']} ({len(turns)} turn(s))", file=sys.stderr)
    return results


def concurrent_mismatch(
    golden_turn: dict[str, Any], digests: list[dict[str, Any]]
) -> int | None:
    """Index of the first concurrent run whose wav differs from the solo golden turn, or None."""
    for i, d in enumerate(digests):
        if d["wav_sha256"] != golden_turn["wav_sha256"]:
            return i
    return None


async def _check_concurrent(engine: Any, golden_turn: dict[str, Any], n: int) -> None:
    """``n`` copies of the first prompt at once (concurrent driver rows): each wav equals the solo golden."""

    async def one() -> dict[str, Any]:
        chunks = [c async for c in engine.stream(PROMPTS[0]["turns"][0])]
        return digest_audio(chunks)

    digests = await asyncio.gather(*(one() for _ in range(n)))
    bad = concurrent_mismatch(golden_turn, list(digests))
    print(
        f"concurrent x{n}: {'equal' if bad is None else f'run {bad} differs'}",
        file=sys.stderr,
    )
    if bad is not None:
        sys.exit(4)


def cancel_verdict(
    total_audio: int, before: int, after: int, cancel_after: int, rows_left: int
) -> str | None:
    """Why a cancel mid-Talker is wrong, or None. ``total_audio`` is the uncancelled run's audio chunk count,
    ``before`` / ``after`` the chunks seen up to and past the cancel, ``rows_left`` the driver rows afterwards."""
    if total_audio <= cancel_after:
        return f"the uncancelled run has only {total_audio} audio chunk(s); cannot cancel after {cancel_after}"
    if before != cancel_after:
        return f"cancel fired after {before} audio chunk(s), wanted {cancel_after}"
    if after > 1:
        return f"{after} audio chunk(s) arrived after the cancel (allowed: 1)"
    if rows_left:
        return f"{rows_left} driver row(s) still held after the cancel"
    return None


async def _check_cancel(engine: Any, cancel_after: int) -> None:
    """Cancel mid-Talker: set the event after ``cancel_after`` audio chunks; the stream ends within one chunk."""
    import threading

    text = PROMPTS[0]["turns"][0]
    total = sum([1 async for c in engine.stream(text) if c.kind == "audio"])
    event = threading.Event()
    before = after = 0
    async for c in engine.stream(text, cancel=event):
        if c.kind != "audio":
            continue
        if event.is_set():
            after += 1
        else:
            before += 1
            if before == cancel_after:
                event.set()
    await asyncio.sleep(0.2)
    driver = engine._runner.driver
    rows = len(driver.rows) if driver is not None else 0
    bad = cancel_verdict(total, before, after, cancel_after, rows)
    print(
        f"cancel after {cancel_after}/{total} chunks: {bad or 'ok'} "
        f"(after={after}, rows_left={rows}, busy={engine._runner.busy()})",
        file=sys.stderr,
    )
    if bad is not None:
        sys.exit(5)


async def _capture_all(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The engine starts a served Engine for the model path (the round driver hosts the Thinker)."""
    from yunshu_engine import engagement
    from yunshu_engine.omni_engine import OmniEngine

    engine = OmniEngine(args.model_path, talker_temperature=0.0)
    try:
        out = await _capture_async(engine, args)
        if args.concurrent:
            await _check_concurrent(engine, out[0]["turns"][0], args.concurrent)
        if args.cancel_after_chunks:
            await _check_cancel(engine, args.cancel_after_chunks)
        print(
            f"engagement: {json.dumps(engagement.snapshot(), default=str)}",
            file=sys.stderr,
        )
        return out
    finally:
        await engine.aclose()


def capture(args: argparse.Namespace) -> dict[str, Any]:
    """Capture every PROMPTS entry."""
    return make_document(args.model_path, asyncio.run(_capture_all(args)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_path", help="Qwen3-Omni model directory")
    parser.add_argument("--image", default=None, help="image file for text_image")
    parser.add_argument("--audio", default=None, help="wav file for audio_in")
    parser.add_argument(
        "--concurrent",
        type=int,
        default=0,
        help="also run N copies of prompt 0 at once",
    )
    parser.add_argument(
        "--cancel-after-chunks",
        type=int,
        default=0,
        help="also cancel prompt 0 after N audio chunks (mid-Talker) and check the stream and driver end",
    )
    parser.add_argument("--out", required=True, help="output golden JSON path")
    args = parser.parse_args(argv)
    missing = _missing_media(args)
    if missing:
        print(f"missing media argument(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    document = capture(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
