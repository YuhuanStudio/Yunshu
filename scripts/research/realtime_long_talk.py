"""A long voice conversation on one /v1/realtime session: first-audio latency of each of ten turns, the chat model
hearing the audio, with the audio feature cache on and off (YUNSHU_VISION_CACHE_GB=0), one server each.

The turns are spoken by the served TTS model. The history grows by one clip and one reply a turn. A turn whose
prompt did not grow by at least its audio ends the run.
"""

import argparse
import base64
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TURNS = (
    "I am planning a trip to Japan in April and I would like some advice about what to pack for the weather.",
    "We will spend the first three days in Tokyo. What should we see there if we like old temples and quiet parks?",
    "My friend does not eat meat. How can she explain that politely when we order food in a small restaurant?",
    "After Tokyo we want to take the train to Kyoto. Roughly how long does that journey take on the fast train?",
    "接下来我们会去大阪两天，有什么适合晚上散步的地方可以推荐吗？",
    "如果那几天下雨，有什么室内的活动适合两个人一起去？",
    "Please remind me which month I said we are travelling, and what that means for the cherry blossoms.",
    "What is a sensible daily budget for two people, not counting the hotel and the train tickets?",
    "我朋友不吃肉这件事，在京都有什么需要特别注意的吗？",
    "Finally, give me a short list of the three most important things to prepare before we leave.",
)  # fmt: skip


def turn(ws, pcm: bytes) -> dict:
    for i in range(0, len(pcm), 4800):
        chunk = base64.b64encode(pcm[i : i + 4800]).decode()
        ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": chunk}))
    start = time.perf_counter()
    ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
    ws.send(json.dumps({"type": "response.create"}))
    first = None
    while True:
        ev = json.loads(ws.recv(timeout=300))
        if ev["type"] == "error":
            raise RuntimeError(f"realtime: {ev['error']}")
        if ev["type"] == "response.output_audio.delta":
            first = first or time.perf_counter() - start
        elif ev["type"] == "response.done":
            break
    usage = ev["response"].get("usage") or {}
    if first is None:
        raise RuntimeError(f"no spoken reply: {ev['response'].get('status')}")
    return {
        "first_audio_ms": round(first * 1000),
        "audio_s": round(len(pcm) / 48000, 1),
        "input_tokens": usage.get("input_tokens"),
        "cached_tokens": (usage.get("input_token_details") or {}).get("cached_tokens"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tts", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from realtime_audio_modes import as_bytes, pcm24
    from websockets.sync.client import connect

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result, clips = {}, []
    token = "talk-token"
    for name, cache in (("cache", None), ("no-cache", "0")):
        home = Path(tempfile.mkdtemp(prefix="talk-", dir=args.scratch))
        mdir = home / "models"
        mdir.mkdir()
        for m in (args.model, args.tts, args.asr):
            (mdir / m.name).symlink_to(m.resolve())
        sets = [f"YUNSHU_AUTH_TOKEN={token}", "YUNSHU_REALTIME_AUDIO_INPUT=direct"]
        if cache is not None:
            sets.append(f"YUNSHU_VISION_CACHE_GB={cache}")
        srv = Srv(
            str(args.model),
            args.src,
            home,
            home / "server.log",
            sets,
            models_dir=str(mdir),
            token=token,
        )
        rows = result[name] = []
        try:
            srv.wait_ready()
            headers = {"Authorization": f"Bearer {token}"}
            with httpx.Client(headers=headers, timeout=900) as client:
                for m in (args.tts, args.asr, args.model):
                    r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                    if r.status_code != 200:
                        raise RuntimeError(f"load {m.name}: {r.text[:300]}")
                if not clips:
                    for text in TURNS:
                        body = {"model": args.tts.name, "input": text}
                        r = client.post(
                            f"{srv.url}/v1/audio/speech",
                            json={**body, "response_format": "wav"},
                        )
                        r.raise_for_status()
                        clips.append(as_bytes(pcm24(r.content)))
            with connect(
                f"{srv.url.replace('http', 'ws')}/v1/realtime?model={args.model.name}",
                additional_headers=headers,
                max_size=None,
            ) as ws:
                json.loads(ws.recv(timeout=60))
                session = {
                    "type": "realtime",
                    "output_modalities": ["audio"],
                    "instructions": "Answer in one short sentence.",
                    "max_output_tokens": 1024,
                    "audio": {"input": {"turn_detection": None}},
                }
                ws.send(json.dumps({"type": "session.update", "session": session}))
                before = 0
                for i, pcm in enumerate(clips):
                    row = turn(ws, pcm)
                    row["turn"] = i + 1
                    rows.append(row)
                    print(name, json.dumps(row), flush=True)
                    if row["input_tokens"] - before < 13 * int(row["audio_s"]):
                        raise RuntimeError(f"turn {i + 1} did not carry its audio")
                    before = row["input_tokens"]
        finally:
            srv.kill()
            log = (home / "server.log").read_text(errors="replace")
            args.out.with_suffix(f".{name}.log").write_text(log[-200_000:])
            args.out.write_text(json.dumps(result, indent=1))
        on = "clips are encoded once" in log
        if on is not (name == "cache"):
            raise SystemExit(
                f"{name}: the audio feature store was {'on' if on else 'off'}"
            )


if __name__ == "__main__":
    main()
