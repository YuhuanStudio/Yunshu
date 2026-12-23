#!/usr/bin/env python3
"""SPEC-90 cell: a screenshot-driven agent, one new image and one tool call per turn.

Warm pass: the turns in order with the prefix cache; per turn cached tokens, wall seconds and the first tokens with
their logprobs. Cold pass: each turn again with the cache cleared. A restored turn must give the cold turn's tokens
with logprobs within --tol.

``--expect-reuse``: turn N+1 must really restore turn N: at least turn N's prompt up to before its own screenshot (its
growth over turn N-1, plus 128 tokens of slack). ``--text-first``: turn 0 has no image, and turn 1 (the first image)
must restore all of it but the last 128 tokens. ``--cache-control``: the Messages API path with cache_control markers
on the system text and the last two user turns, as a coding agent sends them.

    media_prefix_cells.py MODEL [--turns 12] [--expect-reuse] [--text-first] [--cache-control]
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import time

MAX_TOKENS = 16
SLACK = 128
SYSTEM = "You drive a desktop application. " * 40

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "click",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
            },
        },
    }
]


def screenshot(turn: int) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (896, 560), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        (40, 40 + turn * 20, 500, 120 + turn * 20), fill=(30 + turn * 17, 80, 160)
    )
    draw.text(
        (60, 60 + turn * 20),
        f"STEP {turn} button-{turn * 7}",
        fill=(255, 255, 255),
        font_size=30,
    )
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def user_turn(turn: int, image: str) -> list[dict]:
    """The messages a turn adds: the tool result of the previous click, then the new screenshot."""
    out: list[dict] = []
    if turn:
        out.append(
            {
                "role": "tool",
                "tool_call_id": f"c{turn - 1}",
                "name": "click",
                "content": "clicked",
            }
        )
    text = (
        "Here is the screen now. Name the button and click it."
        if turn
        else "Drive the app: click the button."
    )
    out.append(
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": text},
            ],
        }
    )
    return out


def assistant_turn(turn: int) -> dict:
    """A fixed reply, so both passes and both sides see one history."""
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": f"The button of step {turn} is visible.",
        "tool_calls": [
            {
                "id": f"c{turn}",
                "type": "function",
                "function": {
                    "name": "click",
                    "arguments": json.dumps({"target": f"button-{turn * 7}"}),
                },
            }
        ],
    }


def conversation(turns: int, text_first: bool, image=screenshot) -> list[list[dict]]:
    """The prompt of every turn."""
    history: list[dict] = [{"role": "system", "content": SYSTEM}]
    prompts = []
    for turn in range(turns):
        reply = assistant_turn(turn)
        if text_first and not turn:
            text = "Drive the app. " + "Be careful with every button. " * 200
            history.append({"role": "user", "content": text})
            reply = {"role": "assistant", "content": "Show me the screen."}
        else:
            added = user_turn(turn, image(turn))
            # after a text-only turn there is no call to answer
            history += added[-1:] if text_first and turn == 1 else added
        prompts.append(list(history))
        history.append(reply)
    return prompts


def to_anthropic(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """``(system blocks, messages)`` of the Messages API for the cell's OpenAI-shaped history."""
    system: list[dict] = []
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            system.append({"type": "text", "text": m["content"]})
            continue
        if role == "tool":
            role = "user"
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": m["tool_call_id"],
                    "content": m["content"],
                }
            ]
        elif role == "assistant" and m.get("tool_calls"):
            blocks = [
                {
                    "type": "tool_use",
                    "id": c["id"],
                    "name": c["function"]["name"],
                    "input": json.loads(c["function"]["arguments"]),
                }
                for c in m["tool_calls"]
            ]
        elif isinstance(m["content"], str):
            blocks = [{"type": "text", "text": m["content"]}]
        else:
            blocks = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": p["image_url"]["url"].split(",", 1)[1],
                    },
                }
                if p["type"] == "image_url"
                else dict(p)
                for p in m["content"]
            ]
        if out and out[-1]["role"] == role:
            out[-1]["content"] += blocks
        else:
            out.append({"role": role, "content": blocks})
    return system, out


def mark(system: list[dict], messages: list[dict]) -> None:
    """cache_control where a coding agent puts it: the system text and the last two user turns."""
    control = {"type": "ephemeral"}
    if system:
        system[-1]["cache_control"] = control
    for m in [m for m in messages if m["role"] == "user"][-2:]:
        texts = [b for b in m["content"] if b["type"] == "text"]
        if texts:
            texts[-1]["cache_control"] = control


def compare(
    warm: list[dict],
    cold: list[dict],
    tol: float,
    expect_reuse: bool,
    text_first: bool = False,
) -> list[str]:
    """What fails the cell; empty when it passes."""
    bad = []
    for i, (w, c) in enumerate(zip(warm, cold, strict=True)):
        if not c["tokens"] or not w["tokens"]:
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
        if not expect_reuse or not i:
            continue
        need = 1
        if i >= 2:
            before = warm[i - 1]["prompt"]
            need = max(1, before - (before - warm[i - 2]["prompt"]) - SLACK)
        elif text_first:
            need = max(1, warm[0]["prompt"] - SLACK)
        if w["cached"] < need:
            bad.append(
                f"turn {i}: restored {w['cached']} tokens, turn {i - 1} should have left at least {need}"
            )
    return bad


def messages_api(messages: list[dict]) -> tuple[list[dict], dict]:
    """``(engine messages, cache plan)`` as /v1/messages builds them from a marked request."""
    from yunshu_engine.prompt_caching import mark_anthropic, strip_markers
    from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
    from yunshu_gateway.wire.parsers.anthropic_messages import convert_messages

    system, turns = to_anthropic(messages)
    mark(system, turns)
    req = AnthropicMessagesRequest(
        model="m", max_tokens=MAX_TOKENS, system=system, messages=turns
    )
    plan = mark_anthropic(req)
    converted, _ = convert_messages(req.messages, has_images=True)
    text = " ".join(b["text"] for b in req.system)
    converted = [{"role": "system", "content": text}, *converted]
    plan["messages"] = converted
    return strip_markers(converted, plan["markers"]), plan


async def run_turn(engine, messages: list[dict], cache_control: bool) -> dict:
    extra = {}
    if cache_control:
        messages, extra["prompt_cache_plan"] = messages_api(messages)
    t0 = time.perf_counter()
    out = await engine.generate(
        messages=messages,
        tools=TOOLS,
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        enable_thinking=False,
        logprobs=True,
        **extra,
    )
    lps = out["logprobs"] or []
    return {
        "wall": time.perf_counter() - t0,
        "cached": out["cached_tokens"] or 0,
        "prompt": out["prompt_tokens"],
        "tokens": [x["token_id"] for x in lps],
        "logprobs": [x["logprob"] for x in lps],
    }


async def on_mlx(engine, fn, *args):
    return await asyncio.get_running_loop().run_in_executor(engine._executor, fn, *args)


def forget(engine, store) -> None:
    """Empty the prefix cache and the image features: the cold pass prefills and encodes everything again."""
    engine._apc_backend.clear()
    if store is not None:
        store.reclaim(store.nbytes())


def tower_check(engine) -> float | None:
    """Largest difference between two screenshots' features as the runner makes them (one image at a time, in slices)
    and as the model's tower makes them in one batch; None for a model that keeps no features."""
    import tempfile
    from pathlib import Path

    runner = engine._batch_runner
    if getattr(runner, "feature_store", None) is None:
        return None

    def run():
        where = Path(tempfile.mkdtemp())
        paths = []
        for turn in (1, 2):
            path = where / f"{turn}.png"
            path.write_bytes(base64.b64decode(screenshot(turn).split(",", 1)[1]))
            paths.append(str(path))
        prompt = "<|vision_start|><|image_pad|><|vision_end|>" * 2
        steps = runner.vision_feature_steps(prompt, paths, 0.04)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                raw, features, _ = done.value
                break
        vt = engine._model.vision_tower
        pixels = raw["pixel_values"].astype(vt.patch_embed.proj.weight.dtype)
        batch = vt(pixels, raw["image_grid_thw"])[0]
        return float(abs(batch.astype(features.dtype) - features).max().item())

    return engine._executor.submit(run).result()


async def main(args) -> int:
    # RAM tier only: an SSD tier keeps checkpoints of earlier runs, which the cold pass would restore
    os.environ["YUNSHU_APC_DISK"] = "0"
    import yunshu_engine
    from yunshu_engine.engine import Engine

    engine = Engine(args.model)
    # start(), not load(): the weights and the streams must be made on the engine's own thread
    await engine.start()
    prompts = conversation(args.turns, args.text_first)
    warm = [await run_turn(engine, p, args.cache_control) for p in prompts]
    store = getattr(engine._batch_runner, "feature_store", None)
    if store is not None:
        mib = store.nbytes() / 2**20
        print(f"image features held: {len(store)} images, {mib:.1f} MiB")
    cold = []
    for p in prompts:
        await on_mlx(engine, forget, engine, store)
        cold.append(await run_turn(engine, p, args.cache_control))
    print("CODE", yunshu_engine.__file__)
    for i, (w, c) in enumerate(zip(warm, cold, strict=True)):
        print(
            f"turn {i:2d} prompt {w['prompt']} warm cached {w['cached']} {w['wall']:.2f}s | cold {c['wall']:.2f}s"
        )
    bad = compare(warm, cold, args.tol, args.expect_reuse, args.text_first)
    diff = tower_check(engine)
    if diff is not None:
        print(f"features one at a time against one batch: max abs diff {diff:.2e}")
        if not diff <= args.tol:
            bad.append(f"image features differ from the batched tower by {diff:.2e}")
    for b in bad:
        print("FAIL", b)
    print("RESULT", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--expect-reuse", action="store_true")
    ap.add_argument("--text-first", action="store_true")
    ap.add_argument("--cache-control", action="store_true")
    sys.exit(asyncio.run(main(ap.parse_args())))
