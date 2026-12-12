"""SPEC-28 real use: one Claude Agent SDK turn against a local Yunshu endpoint (Anthropic route).

Tools are in-process SDK MCP tools that call the server's own routes: OCR a screenshot, embed the text, and speak the
answer through TTS. The agent (Qwen4 behind /v1/messages) decides the order. Per-step latency and the whole wall time
are written as one JSON line. Run with the SDK venv (scripts/research does not depend on it):
  s28-sdk-venv/bin/python s28_sdk_turn.py --base http://127.0.0.1:8000 --key-file KEY --image screenshot.png --out out.jsonl
The key file is read, never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ResultMessage,
    create_sdk_mcp_server,
    query,
    tool,
)

LLM = "Qwen4-35B-A3B-oQ4e-mtp"


def build(base: str, key: str, image: Path, steps: list[dict]):
    h = {"Authorization": f"Bearer {key}"} if key else {}
    client = httpx.Client(base_url=base, headers=h, timeout=600)

    def timed(name, fn):
        t0 = time.monotonic()
        out = fn()
        steps.append({"step": name, "s": round(time.monotonic() - t0, 3)})
        return out

    @tool(
        "ocr_screenshot", "Read all text in the user's screenshot (no arguments).", {}
    )
    async def ocr(_args):
        def go():
            with image.open("rb") as fh:
                r = client.post(
                    "/v1/ocr",
                    files={"file": ("s.png", fh, "image/png")},
                    data={"model": "GLM-OCR-bf16"},
                )
            r.raise_for_status()
            return (r.json().get("text") or "")[:1500]

        text = await asyncio.to_thread(timed, "ocr", go)
        return {"content": [{"type": "text", "text": text}]}

    @tool(
        "embed_text",
        "Embed a text for the memory index; returns the vector size.",
        {"text": str},
    )
    async def embed(args):
        def go():
            r = client.post(
                "/v1/embeddings",
                json={"model": "Qwen3-Embedding-0.6B", "input": [args["text"][:2000]]},
            )
            r.raise_for_status()
            return len(r.json()["data"][0]["embedding"])

        dim = await asyncio.to_thread(timed, "embed", go)
        return {"content": [{"type": "text", "text": f"embedded, {dim} dimensions"}]}

    @tool("speak", "Say a short sentence aloud to the user.", {"sentence": str})
    async def speak(args):
        def go():
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": "Kokoro-82M-bf16",
                    "input": args["sentence"][:300],
                    "voice": "af_heart",
                    "response_format": "wav",
                },
            )
            r.raise_for_status()
            return len(r.content)

        n = await asyncio.to_thread(timed, "tts", go)
        return {"content": [{"type": "text", "text": f"spoken, {n} bytes of audio"}]}

    return create_sdk_mcp_server("aux", tools=[ocr, embed, speak]), [client]


async def run(a) -> dict:
    key = Path(a.key_file).read_text().strip() if a.key_file else "local"
    steps: list[dict] = []
    server, clients = build(a.base, key if a.key_file else "", Path(a.image), steps)
    opts = ClaudeAgentOptions(
        model=LLM,
        mcp_servers={"aux": server},
        allowed_tools=[
            "mcp__aux__ocr_screenshot",
            "mcp__aux__embed_text",
            "mcp__aux__speak",
        ],
        tools=[],
        setting_sources=[],
        max_turns=10,
        system_prompt="You are a desktop assistant. Use the tools exactly as asked, then answer briefly.",
        env={
            **os.environ,
            "ANTHROPIC_BASE_URL": a.base,
            "ANTHROPIC_API_KEY": key,
            "ANTHROPIC_AUTH_TOKEN": key,
        },
    )
    prompt = (
        "Step 1: call ocr_screenshot. Step 2: call embed_text with the text you read. "
        "Step 3: write one sentence saying what the screenshot is about. Step 4: call speak with that sentence."
    )
    t0 = time.monotonic()
    result, err, tool_order = None, None, []
    try:
        async for m in query(prompt=prompt, options=opts):
            for blk in getattr(m, "content", None) or []:
                if getattr(blk, "name", None):
                    tool_order.append(blk.name.split("__")[-1])
            if isinstance(m, ResultMessage):
                result = {
                    "is_error": m.is_error,
                    "turns": m.num_turns,
                    "text": (m.result or "")[:300],
                }
    except Exception as e:
        err = repr(e)
    wall = round(time.monotonic() - t0, 3)
    for c in clients:
        c.close()
    ok = (
        err is None
        and result is not None
        and not result["is_error"]
        and {"ocr", "embed", "tts"} <= {s["step"] for s in steps}
    )
    return {
        "label": a.label,
        "ok": ok,
        "wall_s": wall,
        "steps": steps,
        "tool_order": tool_order,
        "result": result,
        "error": err,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--key-file", default="")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="run")
    a = ap.parse_args()
    rec = asyncio.run(run(a))
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
