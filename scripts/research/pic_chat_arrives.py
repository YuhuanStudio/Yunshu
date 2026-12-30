"""A chat that starts while a picture is being drawn: its first token and longest stop, on a real server.

``--threshold`` sets the pixel count above which a step is cut and the VAE decodes in parts (the engine's own when
absent). Needs the GPU: run through gpuq.

    python scripts/research/pic_chat_arrives.py --repo DIR --chat NAME --models-dir DIR --image NAME --out DIR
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
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_len import check_served_length  # noqa: E402

SERVE = """
import sys, uvicorn
import yunshu_engine.mflux_layer as layer
threshold = int(sys.argv[2])
if threshold:
    layer.SLICE_ABOVE_PIXELS = layer.DECODE_IN_PARTS_ABOVE_PIXELS = threshold
uvicorn.run("yunshu_gateway.main:app", host="127.0.0.1", port=int(sys.argv[1]))
"""


def summary(rows: list[dict]) -> dict:
    """Median and worst of each figure over the chats."""
    return {
        key: {
            "median": round(statistics.median(r[key] for r in rows)),
            "worst": round(max(r[key] for r in rows)),
        }
        for key in ("first_token_ms", "longest_stop_ms")
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--chat", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--threshold", type=int, default=0)
    ap.add_argument("--port", type=int, default=18992)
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
        [sys.executable, "-c", SERVE, str(args.port), str(args.threshold)],
        cwd=args.repo,
        env=_hermetic.server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        client = httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=900)
        for _ in range(300):
            if server.poll() is not None:
                raise SystemExit("server exited: see server.log")
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(1)

        def chat_once(number: int) -> dict:
            body = {
                "model": args.chat,
                "messages": [{"role": "user", "content": f"Count from {number}."}],
                "max_tokens": 120,
                "ignore_eos": True,
                "stream": True,
                "stream_options": {"include_usage": True},
                "enable_thinking": False,
            }
            sent = time.monotonic()
            times: list[float] = []
            usage = None
            with client.stream("POST", "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    r.read()
                    raise SystemExit(f"chat: {r.status_code} {r.text[:600]}")
                for line in r.iter_lines():
                    if not line.startswith("data: {"):
                        continue
                    chunk = json.loads(line[6:])
                    usage = chunk.get("usage") or usage
                    delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                    if delta.get("content"):
                        times.append(time.monotonic())
            check_served_length(16, usage, tol=16)
            if len(times) < 2:
                raise SystemExit("the chat sent no text")
            return {
                "first_token_ms": (times[0] - sent) * 1000,
                "longest_stop_ms": max(
                    b - a for a, b in zip(times, times[1:], strict=False)
                )
                * 1000,
            }

        def picture(seed: int) -> None:
            r = client.post(
                "/v1/images/generations",
                json={
                    "model": args.image,
                    "prompt": "a red fox sitting in fresh snow, photograph",
                    "size": f"{args.size}x{args.size}",
                    "seed": seed,
                },
            )
            if r.status_code != 200:
                raise SystemExit(f"picture: {r.status_code} {r.text[:600]}")

        chat_once(0)
        t0 = time.monotonic()
        picture(1)  # both models are loaded
        t0 = time.monotonic()
        picture(2)
        alone_s = time.monotonic() - t0
        quiet = [chat_once(i) for i in range(1, 4)]
        rows, pictures = [], []
        # the chat arrives at a different point of the picture each time
        for i, share in enumerate((0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9)):
            failed: list[BaseException] = []

            def draw(seed: int = 10 + i) -> None:
                t = time.monotonic()
                try:
                    picture(seed)
                except BaseException as error:  # noqa: BLE001 - raised below
                    failed.append(error)
                pictures.append(time.monotonic() - t)

            worker = threading.Thread(target=draw)
            worker.start()
            time.sleep(alone_s * share)
            rows.append(chat_once(100 + i))
            worker.join()
            if failed:
                raise failed[0]
        result = {
            "image": args.image,
            "size": args.size,
            "threshold": args.threshold,
            "picture_alone_s": round(alone_s, 2),
            "picture_beside_s": round(statistics.median(pictures), 2),
            "chat_alone": summary(quiet),
            "chat_arriving": summary(rows),
            "rows": [{k: round(v) for k, v in r.items()} for r in rows],
        }
        (out / "result.json").write_text(json.dumps(result, indent=1))
        print("RESULT", json.dumps(result), flush=True)
        return 0
    finally:
        server.kill()
        server.wait()


if __name__ == "__main__":
    sys.exit(main())
