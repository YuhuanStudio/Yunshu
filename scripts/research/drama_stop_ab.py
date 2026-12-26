"""A Drama reply that is not streamed, before and after it can be stopped between two frames.

For each source tree on a real server: the WAV of a seeded two-paragraph text (the two must be byte-equal), then how
long the GPU stays busy after a client leaves. The server is always killed. A failed step ends the run.
"""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from speech_stop_check import LONG, excess

TEXT = (
    "The keeper climbed the stairs at dusk and lit the lamp.\n\n"
    "Far out, a small boat turned toward the light and came home."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--tts", type=Path, required=True)
    parser.add_argument("--src", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in args.src:
        home = Path(tempfile.mkdtemp(prefix="dstop-", dir=args.scratch))
        mdir = home / "models"
        mdir.mkdir()
        for m in (args.chat, args.tts):
            (mdir / m.name).symlink_to(m.resolve())
        token = "stop-check-token"
        srv = Srv(
            str(args.chat),
            src,
            home,
            home / "server.log",
            [f"YUNSHU_AUTH_TOKEN={token}", "YUNSHU_CACHE_RESERVE_PCT=1"],
            models_dir=str(mdir),
            token=token,
        )
        try:
            srv.wait_ready()
            rows.append({"src": src, **measure(httpx, srv.url, token, args)})
            args.out.write_text(json.dumps(rows, indent=1))
            print(json.dumps(rows[-1]), flush=True)
        finally:
            srv.kill()
    if len({row["wav_sha256"] for row in rows}) != 1:
        raise SystemExit("the audio differs between the source trees")


def measure(httpx, url, token, args) -> dict:
    client = httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=600)
    client.post(
        f"{url}/v1/models/load", json={"model": args.tts.name}
    ).raise_for_status()

    def speech(text, timeout=600.0) -> tuple[float, bytes]:
        body = {
            "model": args.tts.name,
            "input": text,
            "seed": 3,
            "response_format": "wav",
        }
        start = time.perf_counter()
        reply = client.post(f"{url}/v1/audio/speech", json=body, timeout=timeout)
        reply.raise_for_status()
        return time.perf_counter() - start, reply.content

    speech("Hello there.")
    whole_s, wav = speech(TEXT)
    again = speech(TEXT)[1]
    if wav != again:
        raise RuntimeError("one seed gave two different replies")
    idle = [speech("Hello there.")[0] for _ in range(args.reps + 2)]
    after = []
    for _ in range(args.reps):
        try:
            speech(LONG, timeout=1.5)
        except httpx.TimeoutException:
            after.append(speech("Hello there.")[0])
            time.sleep(1)
            continue
        raise RuntimeError("the long reply ended before the client left")
    client.close()
    return {
        "wav_sha256": hashlib.sha256(wav).hexdigest(),
        "wav_bytes": len(wav),
        "whole_reply_s": round(whole_s, 2),
        "idle_ms": round(1000 * statistics.median(idle)),
        "gpu_busy_after_ms": excess(after, idle),
    }


if __name__ == "__main__":
    main()
