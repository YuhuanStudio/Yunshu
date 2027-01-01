#!/usr/bin/env python3
"""Real picture requests of one vision checkpoint: cached tokens per turn and whether the reply is right.

Each turn shows a new picture with one large number and asks for it; the last turn has no picture and asks for the first
number again. The history holds the right answers, so each prompt extends the one before. Warm pass: the turns in order.
Cold pass: each turn with the cache and the image features cleared. The run fails when a restored turn does not give the
cold turn's tokens (logprobs within --tol). A wrong answer that the cold run also gives is the model's and is reported,
not failed.

    vision_family_table.py MODEL [--short] [--text]

--short: no long system text, a conversation of a few hundred tokens. --text: the pictures written as text (control).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import sys
import time

NUMBERS = (47, 862, 315, 90)
MAX_TOKENS = 12
SYSTEM = "You read numbers in pictures and answer with the number only. "
PADDING = "Look carefully and do not guess. " * 120
ASK = "Which number is in this picture? Answer with the number only."
RECALL = "Which number was in the first picture? Answer with the number only."


def picture(number: int) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (448, 448), (255, 255, 255))
    ImageDraw.Draw(img).text(
        (224, 224), str(number), fill=(0, 0, 0), font_size=170, anchor="mm"
    )
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def conversation(short: bool, image=picture) -> list[tuple[list[dict], int]]:
    """``(prompt, right number)`` of every turn."""
    history: list[dict] = [
        {"role": "system", "content": SYSTEM if short else SYSTEM + PADDING}
    ]
    turns = []
    for number in NUMBERS:
        if (
            image is None
        ):  # the text control: the same turns with the picture written out
            parts = (
                f"The picture shows the number {number}. "
                + "It is black on white. " * 10
                + ASK
            )
        else:
            parts = [
                {"type": "image_url", "image_url": {"url": image(number)}},
                {"type": "text", "text": ASK},
            ]
        history.append({"role": "user", "content": parts})
        turns.append((list(history), number))
        history.append({"role": "assistant", "content": str(number)})
    history.append({"role": "user", "content": RECALL})
    turns.append((list(history), NUMBERS[0]))
    return turns


def right(text: str, number: int) -> bool:
    found = re.findall(r"\d+", text or "")
    return bool(found) and found[0] == str(number)


def judge(warm: list[dict], cold: list[dict], tol: float) -> list[str]:
    bad = []
    for i, (w, c) in enumerate(zip(warm, cold, strict=True)):
        if not w["tokens"] or not c["tokens"]:
            bad.append(f"turn {i}: no tokens")
        elif w["tokens"] != c["tokens"]:
            bad.append(f"turn {i}: tokens differ from the cold run")
        elif (
            max(abs(a - b) for a, b in zip(w["logprobs"], c["logprobs"], strict=True))
            > tol
        ):
            bad.append(f"turn {i}: logprobs differ by more than {tol}")
        if c["cached"]:
            bad.append(f"turn {i}: the cold run restored {c['cached']} tokens")
    return bad


async def run_turn(engine, messages: list[dict], number: int) -> dict:
    t0 = time.perf_counter()
    out = await engine.generate(
        messages=messages,
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        enable_thinking=False,
        logprobs=True,
    )
    lps = out["logprobs"] or []
    return {
        "wall": round(time.perf_counter() - t0, 3),
        "cached": out["cached_tokens"] or 0,
        "prompt": out["prompt_tokens"],
        "text": out["text"],
        "right": right(out["text"], number),
        "tokens": [x["token_id"] for x in lps],
        "logprobs": [x["logprob"] for x in lps],
    }


def forget(engine) -> None:
    if engine._apc_backend is not None:
        engine._apc_backend.clear()
    store = getattr(engine._batch_runner, "feature_store", None)
    if store is not None:
        store.reclaim(store.nbytes())


async def main(args) -> int:
    os.environ["YUNSHU_APC_DISK"] = (
        "0"  # an SSD tier of an earlier run would feed the cold pass
    )
    from yunshu_engine.engine import Engine

    engine = Engine(args.model)
    await engine.start()
    turns = conversation(args.short, image=None if args.text else picture)
    warm = [await run_turn(engine, p, n) for p, n in turns]
    cost = getattr(engine._apc_backend, "media_restore_cost", None)
    skips = getattr(cost, "skips", 0)
    loop = asyncio.get_running_loop()
    cold = []
    for p, n in turns:
        await asyncio.sleep(
            1.0
        )  # a store that follows a reply must land before it is dropped
        await loop.run_in_executor(engine._executor, forget, engine)
        cold.append(await run_turn(engine, p, n))
    for i, (w, c) in enumerate(zip(warm, cold, strict=True)):
        print(
            f"turn {i} prompt {w['prompt']} cached {w['cached']} wall {w['wall']}s cold {c['wall']}s "
            f"right {w['right']}/{c['right']} text {w['text'][:24]!r}"
        )
    bad = judge(warm, cold, args.tol)
    for b in bad:
        print("FAIL", b)
    row = {
        "model": os.path.basename(args.model.rstrip("/")),
        "short": args.short,
        "text": args.text,
        "cache": engine._apc_backend is not None,
        "cached": [w["cached"] for w in warm],
        "prompt": [w["prompt"] for w in warm],
        "right": sum(w["right"] for w in warm),
        "cold_right": sum(c["right"] for c in cold),
        "of": len(turns),
        "skips": skips,
        "pass": not bad,
    }
    print("ROW", json.dumps(row))
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--tol", type=float, default=0.05)
    sys.exit(asyncio.run(main(ap.parse_args())))
