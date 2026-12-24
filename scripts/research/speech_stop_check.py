"""B-156 on a real server: after an interrupt, how long until the last audio, and until the GPU is free again.

Cases: a Realtime reply being spoken (``response.cancel``), a Realtime text reply being written, a streamed
speech request and a whole-file speech request whose client leaves. "Free" is read with a probe sent right
after the interrupt: its time to first output minus the same probe on an idle server.

The server is always killed. A failed step ends the run.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LONG = " ".join(
    f"This is sentence number {i}, and it goes on long enough to take a while to say."
    for i in range(1, 25)
)


def excess(after: list[float], idle: list[float]) -> int:
    """Milliseconds the GPU was still busy: the probe's median after an interrupt over its median idle."""
    return max(0, round(1000 * (statistics.median(after) - statistics.median(idle))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--tts", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from websockets.sync.client import connect

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    for tts in args.tts:
        home = Path(tempfile.mkdtemp(prefix="stop-", dir=args.scratch))
        mdir = home / "models"
        mdir.mkdir()
        for m in (args.chat, tts):
            (mdir / m.name).symlink_to(m.resolve())
        token = "stop-check-token"
        srv = Srv(
            str(args.chat),
            args.src,
            home,
            home / "server.log",
            [f"YUNSHU_AUTH_TOKEN={token}", "YUNSHU_CACHE_RESERVE_PCT=1"],
            models_dir=str(mdir),
            token=token,
        )
        try:
            srv.wait_ready()
            result[tts.name] = row = measure(httpx, connect, srv.url, token, args, tts)
            args.out.write_text(json.dumps(result, indent=1))
            print(json.dumps({tts.name: row}), flush=True)
        finally:
            srv.kill()


def measure(httpx, connect, url, token, args, tts) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    client = httpx.Client(headers=headers, timeout=600)
    for m in (args.chat, tts):
        client.post(f"{url}/v1/models/load", json={"model": m.name}).raise_for_status()

    def speech(text, stop_after_s=None, stream=True) -> float:
        """Seconds to the first byte; with ``stop_after_s`` the client leaves then."""
        path = "/v1/audio/speech/stream" if stream else "/v1/audio/speech"
        body = {"model": tts.name, "input": text, "seed": 3}
        start = time.perf_counter()
        if stop_after_s is not None and not stream:
            try:
                client.post(url + path, json=body, timeout=stop_after_s)
            except httpx.TimeoutException:
                return 0.0
            return -1.0  # over before it could be left
        first = 0.0
        with client.stream("POST", url + path, json=body) as reply:
            reply.raise_for_status()
            for line in reply.iter_lines():
                if '"audio"' in line and not first:
                    first = time.perf_counter() - start
                    if stop_after_s is None:
                        break
                if (
                    stop_after_s is not None
                    and time.perf_counter() - start >= stop_after_s
                ):
                    break
        return first

    def chat() -> float:
        body = {
            "model": args.chat.name,
            "stream": True,
            "max_tokens": 4,
            "messages": [{"role": "user", "content": f"Say hi. {time.time()}"}],
        }
        start = time.perf_counter()
        with client.stream("POST", f"{url}/v1/chat/completions", json=body) as reply:
            reply.raise_for_status()
            for line in reply.iter_lines():
                if '"content"' in line or '"reasoning' in line:
                    return time.perf_counter() - start
        raise RuntimeError("no token from the chat probe")

    speech("Hello there.")  # warm up
    chat()
    idle_speech = [speech("Hello there.") for _ in range(args.reps + 2)]
    idle_chat = [chat() for _ in range(args.reps + 2)]
    row: dict = {"idle_speech_ms": round(1000 * statistics.median(idle_speech))}

    for name, stream in (("speech_stream", True), ("speech_file", False)):
        after, over = [], 0
        for _ in range(args.reps):
            if speech(LONG, stop_after_s=0.5, stream=stream) < 0:
                over += 1  # a fast model finished first: nothing to interrupt
                continue
            after.append(speech("Hello there."))
            time.sleep(1)
        row[name] = {"ended_before_the_interrupt": over}
        if after:
            row[name]["gpu_busy_after_ms"] = excess(after, idle_speech)

    for name, modality, trigger in (
        ("realtime_voice", ["audio"], "response.output_audio.delta"),
        ("realtime_text", ["text"], "response.output_text.delta"),
    ):
        to_last, to_done, after = [], [], []
        for _ in range(args.reps):
            with connect(
                f"{url.replace('http', 'ws')}/v1/realtime?model={args.chat.name}",
                additional_headers=headers,
                max_size=None,
            ) as ws:
                ws.recv(timeout=60)
                session = {
                    "type": "realtime",
                    "output_modalities": modality,
                    "max_output_tokens": 2048,
                }
                ws.send(json.dumps({"type": "session.update", "session": session}))
                item = {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Tell a long story about a lighthouse.",
                        }
                    ],
                }
                ws.send(json.dumps({"type": "conversation.item.create", "item": item}))
                ws.send(json.dumps({"type": "response.create"}))
                seen = 0
                while seen < (20 if modality == ["text"] else 5):
                    ev = json.loads(ws.recv(timeout=300))
                    if ev["type"] == "error":
                        raise RuntimeError(f"{name}: {ev['error']}")
                    if ev["type"] == "response.done":
                        raise RuntimeError(
                            f"{name}: the reply ended before the interrupt"
                        )
                    seen += ev["type"] == trigger
                start = time.perf_counter()
                ws.send(json.dumps({"type": "response.cancel"}))
                last = start
                while True:
                    ev = json.loads(ws.recv(timeout=60))
                    if ev["type"] == trigger:
                        last = time.perf_counter()
                    if ev["type"] == "response.done":
                        break
                to_last.append(last - start)
                to_done.append(time.perf_counter() - start)
                after.append(chat() if modality == ["text"] else speech("Hello there."))
            time.sleep(1)
        row[name] = {
            "last_delta_ms": round(1000 * statistics.median(to_last)),
            "done_ms": round(1000 * statistics.median(to_done)),
            "gpu_busy_after_ms": excess(
                after, idle_chat if modality == ["text"] else idle_speech
            ),
        }
    client.close()
    return row


if __name__ == "__main__":
    main()
