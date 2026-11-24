"""Repeat the realtime out-of-band `response.input` check N times against one real server.

    python scripts/dev/realtime_oob_probe.py --model PATH [--n 5] [--port 18990]

Prints the reply of each repeat with the per-response temperature unset and with temperature 0 (the check
in realtime_conformance.ga_gaps), then the hit counts. Used to tell sampling noise from a pipeline defect.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.request

sys.path.insert(0, "python")
sys.path.insert(0, os.path.dirname(__file__))
import realtime_conformance as rc  # noqa: E402
from transport_smoke import kill9, start_server  # noqa: E402

from yunshu_verify.serverlaunch import wait_ready  # noqa: E402

ASK = "Reply with exactly the single word PINEAPPLE."


async def one(base: str, model: str, temperature: float | None) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=base + "/v1",
        api_key="x",
        websocket_base_url=base.replace("http", "ws", 1) + "/v1",
    )
    async with client.realtime.connect(model=model) as conn:
        await conn.recv()
        await conn.session.update(
            session={"type": "realtime", "output_modalities": ["text"]}
        )
        await rc.collect_until(conn, {"session.updated", "error"})
        resp = {
            "conversation": "none",
            "output_modalities": ["text"],
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": ASK}],
                }
            ],
        }
        if temperature is not None:
            resp["temperature"] = temperature
        await conn.response.create(response=resp)
        evs = await rc.collect_until(conn, {"response.done", "error"}, 180)
        return "".join(e.delta for e in evs if e.type == "response.output_text.delta")


async def run(base: str, model: str, n: int) -> None:
    for label, temp in (("default", None), ("temperature=0", 0.0)):
        hits = 0
        for _ in range(n):
            text = await one(base, model, temp)
            ok = "PINEAPPLE" in text.upper()
            hits += ok
            print(f"{label}: {'HIT' if ok else 'MISS'} {text!r}", flush=True)
        print(f"RESULT {label}: {hits}/{n}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--port", type=int, default=18990)
    a = ap.parse_args()
    a.model = os.path.expandvars(a.model)
    base = f"http://127.0.0.1:{a.port}"
    p = start_server(a.model, ["--port", str(a.port)])
    try:
        wait_ready(base, p, timeout=420, poll=2)
        model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
        asyncio.run(run(base, model, a.n))
    finally:
        kill9(p)


if __name__ == "__main__":
    main()
