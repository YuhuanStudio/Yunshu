"""Four spoken turns to the converted Fish Thinker in one process, every prefix-cache lookup set beside what the
cache held: the first position where the closest stored entry and the prompt differ, with the text around it. Then
what the audio tower costs in float32 against bfloat16 (time per second of audio, peak memory), the Thinker's and,
with --atd, the turn detector's 300-frame window.
"""

import argparse
import asyncio
import base64
import io
import json
import time
import wave
from pathlib import Path

QUESTIONS = (
    "Which day did the meeting move to?",
    "And what should people bring?",
    "Say the day again.",
    "Thank you. Which day was it?",
)


def first_difference(a, b) -> int:
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )


def closest(entries, ids):
    """``(entry, position)`` of the stored entry sharing the longest prefix with ``ids``, or None."""
    found = [(e, first_difference(e[0], ids)) for e in entries]
    return max(found, key=lambda f: f[1], default=None)


def around(ids, position: int, decode) -> str:
    """The text of ``ids`` around ``position``, a bar at the position; media key ids (negative) are not text."""

    def text(span):
        out, run = "", []
        for t in span:
            if t < 0:
                out, run = out + (decode(run) if run else "") + "<media>", []
            else:
                run.append(t)
        return out + (decode(run) if run else "")

    lo = max(position - 16, 0)
    return (
        repr(text(ids[lo:position])) + " | " + repr(text(ids[position : position + 8]))
    )


def tower_cost(mx, encoder, seconds) -> dict:
    out = {}
    for name, dtype in (("bfloat16", mx.bfloat16), ("float32", mx.float32)):
        encoder.compute = dtype
        for s in seconds:
            frames = int(s * 100)
            mel = mx.random.normal((128, frames)) * 0.3
            mx.eval(encoder(mel), mel)
            mx.clear_cache()
            mx.reset_peak_memory()
            base = mx.get_active_memory()
            start = time.perf_counter()
            for _ in range(5):
                mx.eval(encoder(mel))
            out[f"{name} {s}s"] = {
                "ms": round((time.perf_counter() - start) * 200, 1),
                "extra_peak_mb": round((mx.get_peak_memory() - base) / 2**20),
            }
    return out


async def turns(model: Path, clip: bytes) -> list[dict]:
    from yunshu_engine.engine import Engine

    engine = Engine(str(model))
    await engine.start()
    rows = []
    try:
        manager = engine._apc_backend
        real = manager.lookup_exact_cache
        seen: list = []

        def lookup(token_ids, *args, **kwargs):
            held = [
                (list(e.token_ids), e.extra_hash)
                for e in list(manager._exact_cache.values())
            ]
            got = real(token_ids, *args, **kwargs)
            seen.append((list(token_ids), kwargs.get("extra_hash"), held, got))
            return got

        manager.lookup_exact_cache = lookup
        audio = {"data": base64.b64encode(clip).decode(), "format": "wav"}
        past: list = []
        decode = engine._tokenizer.decode
        for i, question in enumerate(QUESTIONS):
            turn = {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": audio},
                    {"type": "text", "text": question},
                ],
            }
            seen.clear()
            r = await engine.generate(messages=[*past, turn], max_tokens=512)
            answer = r["text"].split("</think>")[-1]
            row = {
                "turn": i + 1,
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "lookups": len(seen),
                # the media restore rule (apc_restore_cost.py): what it skipped, and the times it compares
                "restore_skips": manager.media_restore_cost.skips,
                "cold_ms": round(manager.media_restore_cost.cold_s * 1000, 1),
                "token_ms": round(manager.media_restore_cost.token_s * 1000, 3),
                "answer": answer.strip()[:120],
            }
            if seen:
                ids, namespace, held, _ = seen[0]
                row["stored"] = [len(e[0]) for e in held]
                best = closest(held, ids)
                if best:
                    (tokens, stored_ns), at = best
                    row.update(
                        tip=len(tokens),
                        differs_at=at,
                        same_namespace=stored_ns == namespace,
                        prompt_text=around(ids, at, decode),
                        tip_text=around(tokens, at, decode),
                    )
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            past += [turn, {"role": "assistant", "content": answer}]
    finally:
        await engine.stop()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--atd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with wave.open(str(args.clip)) as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    clip = io.BytesIO()
    with wave.open(clip, "wb") as w:
        w.setparams(params)
        w.writeframes(frames)
    result = {"turns": asyncio.run(turns(args.model, clip.getvalue()))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))

    import mlx.core as mx

    from yunshu_engine.turn_detect.audio_encoder import AudioEncoder

    encoder = AudioEncoder(output_dim=2048)
    weights = {}
    for shard in sorted(args.model.glob("*.safetensors")):
        weights.update(
            {
                k.removeprefix("audio_encoder."): v
                for k, v in mx.load(str(shard)).items()
                if k.startswith("audio_encoder.")
            }
        )
    encoder.load_weights(list(weights.items()), strict=True)
    mx.eval(encoder.parameters())
    result["thinker_tower"] = tower_cost(mx, encoder, (1, 8, 60))
    if args.atd:
        from yunshu_engine.turn_detect.loader import load_checkpoint

        loaded, _ = load_checkpoint(str(args.atd))
        result["atd_window"] = tower_cost(mx, loaded.audio_encoder, (3,))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "turns"}, indent=1))


if __name__ == "__main__":
    main()
