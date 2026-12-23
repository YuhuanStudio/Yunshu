"""SPEC-35 diagnostic: start the oMLX arm and print what the shimmed Qwen4 checkpoint says on a plain chat, a math question
and an Anthropic-route tool turn (the SDK turn that hung in the preflight). Run through gpuq (loads the 35B model)."""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import httpx  # noqa: E402
import s35_window as w  # noqa: E402


def main() -> int:
    work = Path(sys.argv[1])
    work.mkdir(parents=True, exist_ok=True)
    spec = w.arm_servers("omlx", 18995, work)[0]
    proc = w.start_server(spec, work, 900)
    try:
        c = httpx.Client(
            base_url="http://127.0.0.1:18995",
            headers={"Authorization": f"Bearer {w.OMLX_KEY}", "x-api-key": w.OMLX_KEY},
            timeout=300,
        )
        model = "Qwen4-35B-A3B-oQ4e-mtp"
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "max_tokens": 300,
                "messages": [
                    {
                        "role": "user",
                        "content": "What is 17 times 23? Answer with the number only.",
                    }
                ],
            },
        )
        print("CHAT", r.status_code, r.text[:1500], flush=True)
        tools = [
            {
                "name": "ocr_screenshot",
                "description": "Read the text on the screenshot",
                "input_schema": {"type": "object", "properties": {}},
            }
        ]
        r = c.post(
            "/v1/messages",
            json={
                "model": model,
                "max_tokens": 600,
                "system": "You are a desktop assistant. Use the tools exactly as asked, then answer briefly.",
                "tools": tools,
                "messages": [
                    {
                        "role": "user",
                        "content": "Step 1: call ocr_screenshot. Step 2: write one sentence saying what it is about.",
                    }
                ],
            },
        )
        print("MESSAGES", r.status_code, r.text[:2500], flush=True)
        r = c.post(
            "/v1/messages",
            json={
                "model": model,
                "max_tokens": 600,
                "stream": True,
                "tools": tools,
                "messages": [{"role": "user", "content": "Call ocr_screenshot now."}],
            },
        )
        print("STREAM", r.status_code, r.text[:2500], flush=True)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
