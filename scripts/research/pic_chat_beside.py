"""How long a chat stops while a large picture is drawn beside it, on a real server.

Starts the server of ``--repo`` (another checkout for a before / after), loads both models, streams a chat, asks for a
picture while it runs and reports the longest stop between two chat chunks during the picture, the same figure for the
chat alone, and the ``image.block_pause`` engagement counter. Needs the GPU: run through gpuq.

    python scripts/research/pic_chat_beside.py --repo DIR --chat DIR --models-dir DIR --image NAME --out DIR
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_len import check_served_length  # noqa: E402


def stops(times: list[float], start: float, end: float) -> tuple[float, float]:
    """``(longest, median)`` gap in ms between chunks that ends inside ``start``..``end``."""
    gaps = sorted(
        (b - a) * 1000
        for a, b in zip(times, times[1:], strict=False)
        if b > start and a < end
    )
    if not gaps:
        raise ValueError("the chat sent nothing in that time")
    return gaps[-1], gaps[len(gaps) // 2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--chat", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--port", type=int, default=18991)
    args = ap.parse_args(argv)
    import httpx

    out = Path(args.out)
    (out / "home").mkdir(parents=True, exist_ok=True)
    env = dict(
        {k: v for k, v in _hermetic.scrub()[0].items() if k != "YUNSHU_MODEL"},
        HOME=str(out / "home"),
        PYTHONPATH=f"{args.repo}/python:" + os.environ.get("YUNSHU_MFLUX_PATH", ""),
        YUNSHU_MODELS_DIR=args.models_dir,
        YUNSHU_MULTI_MODEL="1",
        YUNSHU_AUTH_DISABLED="true",
        YUNSHU_CONSOLE="0",
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
    )
    log = (out / "server.log").open("w")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "yunshu_gateway.main:app", "--app-dir",
         f"{args.repo}/python", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=args.repo, env=_hermetic.server_env(declared=env), stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip
    base = f"http://127.0.0.1:{args.port}"
    try:
        client = httpx.Client(base_url=base, timeout=900)
        for _ in range(300):
            if server.poll() is not None:
                raise SystemExit("server exited: see server.log")
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(1)

        def picture(size: int) -> bytes:
            r = client.post(
                "/v1/images/generations",
                json={
                    "model": args.image,
                    "prompt": "a red fox sitting in fresh snow, photograph",
                    "size": f"{size}x{size}",
                    "seed": 11,
                },
            )
            if r.status_code != 200:
                raise SystemExit(f"picture: {r.status_code} {r.text[:600]}")
            return base64.b64decode(r.json()["data"][0]["b64_json"])

        warm = client.post(
            "/v1/chat/completions",
            json={
                "model": Path(args.chat).name,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
        )  # both models are loaded before the measured part
        if warm.status_code != 200:
            raise SystemExit(f"chat: {warm.status_code} {warm.text[:600]}")
        # the chat beside the picture starts from a short prompt (the template and one line): 16 +- 16 tokens
        check_served_length(16, warm.json().get("usage"), tol=16)
        picture(512)
        times: list[float] = []
        stop = threading.Event()

        def chat() -> None:
            body = {
                "model": Path(args.chat).name,
                "messages": [
                    {"role": "user", "content": "Write a very long story about a sea."}
                ],
                "max_tokens": 60000,
                "temperature": 1.0,
                "ignore_eos": True,
                "stream": True,
                "enable_thinking": False,
            }
            with client.stream("POST", "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    r.read()
                    print("chat:", r.status_code, r.text[:600], flush=True)
                    return
                for line in r.iter_lines():
                    if line.startswith("data: {"):
                        times.append(time.monotonic())
                    if stop.is_set():
                        return

        worker = threading.Thread(target=chat)
        worker.start()
        time.sleep(8)
        start = time.monotonic()
        raw = picture(args.size)
        end = time.monotonic()
        time.sleep(1)
        stop.set()
        worker.join()
        (out / "picture.png").write_bytes(raw)
        counters = client.get("/v1/yunshu/status").json().get("optimizations", {})
        longest, median = stops(times, start, end)
        alone_longest, alone_median = stops(times, start - 5, start)
        result = {
            "repo": args.repo,
            "size": args.size,
            "picture_s": round(end - start, 2),
            "beside_longest_ms": round(longest),
            "beside_median_ms": round(median, 1),
            "alone_longest_ms": round(alone_longest),
            "alone_median_ms": round(alone_median, 1),
            # where in the picture the longest stops are: (seconds after its start, ms)
            "top_stops": sorted(
                (
                    (round(a - start, 1), round((b - a) * 1000))
                    for a, b in zip(times, times[1:], strict=False)
                    if b > start and a < end
                ),
                key=lambda g: -g[1],
            )[:6],
            "block_pauses": counters.get("image.block_pause", {}).get("count", 0),
        }
        (out / "result.json").write_text(json.dumps(result, indent=1))
        print("RESULT", json.dumps(result), flush=True)
        return 0
    finally:
        server.kill()
        server.wait()


if __name__ == "__main__":
    sys.exit(main())
