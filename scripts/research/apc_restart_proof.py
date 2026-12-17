"""Prove an isolated server restores a long prompt from SSD after SIGTERM."""

import json
import os
import tempfile
import urllib.request
from pathlib import Path

from covaudit_session import Srv


def request(srv, text):
    body = {
        "model": srv.model_id,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 8,
        "temperature": 0,
    }
    req = urllib.request.Request(
        srv.url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as response:
        result = json.load(response)
        print(
            "cache tier:",
            response.headers.get("X-Yunshu-Cache-Tier"),
            "cached:",
            response.headers.get("X-Yunshu-Cached-Tokens"),
            flush=True,
        )
        return result, response.headers.get("X-Yunshu-Cache-Tier")


def main():
    model = os.environ["M3_MODELS"] + "/Qwen3.5-0.8B-MLX-bf16"
    text = (
        " ".join(f"Record {i}: amber birch cedar delta evidence." for i in range(1800))
        + " Summarize briefly."
    )
    with tempfile.TemporaryDirectory(prefix="s56-") as tmp:
        root = Path(tmp)
        srv = Srv(model, str(Path.cwd() / "python"), root / "home", root / "first.log")
        try:
            srv.wait_ready()
            first, _ = request(srv, text)
            assert srv.stop(), "SIGTERM did not finish"
            srv = Srv(
                model, str(Path.cwd() / "python"), root / "home", root / "second.log"
            )
            srv.wait_ready()
            second, tier = request(srv, text)
            cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
            total = second["usage"]["prompt_tokens"]
            print(
                f"restored {cached}/{total} tokens, tier={tier}; first prompt={first['usage']['prompt_tokens']}",
                flush=True,
            )
            assert tier == "ssd" and cached >= total * 0.7
            print("PASS", flush=True)
        finally:
            srv.kill()


if __name__ == "__main__":
    main()
