"""Run one recorded WAV through /v1/realtime on a throwaway server, once with semantic_vad (Fish ATD) and once
with server_vad, and log the event sequence with turn-end-to-first-audio latency.

Models: a chat model, an ASR model and a TTS model served from a temporary models dir; the ATD checkpoint through
YUNSHU_REALTIME_TURN_MODEL. The server is always killed (SIGKILL on its process group) before exit. Nonzero exit
when a mode saw no response or an error event.
"""

import argparse
import base64
import json
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))


def load_pcm24k(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        raw = w.readframes(w.getnframes())
        rate = w.getframerate()
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    n = int(len(x) * 24000 / rate)
    x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return np.clip(x, -32768, 32767).astype("<i2").tobytes()


# The GA event name; the beta name is accepted too.
AUDIO_DELTA = ("response.output_audio.delta", "response.audio.delta")


def summarize(log, *, sent_end_wall):
    """Event timeline summary. ``log`` rows are ``(wall_s, audio_sent_ms, type)``."""
    types = [t for _, _, t in log]
    out = {
        "events": types,
        "errors": [t for t in types if t == "error"],
        "responses": types.count("response.created"),
        "turns": [],
    }
    stops = [r for r in log if r[2] == "input_audio_buffer.speech_stopped"]
    for wall, sent_ms, _ in stops:
        first = next((r for r in log if r[2] in AUDIO_DELTA and r[0] >= wall), None)
        out["turns"].append(
            {
                "speech_stopped_at_audio_ms": sent_ms,
                "first_audio_after_stop_ms": None
                if first is None
                else round((first[0] - wall) * 1000),
                "first_audio_after_audio_end_ms": None
                if first is None
                else round((first[0] - sent_end_wall) * 1000),
            }
        )
    return out


def run_mode(url, token, model, mode, pcm, tail_s, pace):
    from websockets.sync.client import connect

    log = []
    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {token}"}
    with connect(
        f"{url.replace('http', 'ws')}/v1/realtime?model={model}",
        additional_headers=headers,
        max_size=None,
    ) as ws:
        first = json.loads(ws.recv(timeout=60))
        assert first["type"] == "session.created", first
        td = {"type": mode, "create_response": True}
        ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "output_modalities": ["audio"],
                        "instructions": "Reply in one short sentence.",
                        "audio": {
                            "input": {
                                "turn_detection": td,
                                "transcription": {"model": "gpt-4o-transcribe"},
                            }
                        },
                    },
                }
            )
        )
        sent_ms = 0
        step = (
            2400  # 50 ms of 24 kHz PCM16 samples * 2 bytes = 4800 bytes; 100 ms below
        )
        step = 4800  # 100 ms of 24 kHz PCM16
        silence = bytes(2 * 24000 * int(tail_s))
        data = pcm + silence
        next_send = time.perf_counter()
        sent_end_wall = None
        for i in range(0, len(data), step):
            ws.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(data[i : i + step]).decode(),
                    }
                )
            )
            sent_ms = (i + step) // 48
            if i + step >= len(pcm) and sent_end_wall is None:
                sent_end_wall = time.perf_counter()
            next_send += 0.1 / pace
            while True:
                left = next_send - time.perf_counter()
                if left <= 0:
                    break
                try:
                    ev = json.loads(ws.recv(timeout=min(left, 0.05)))
                    log.append((time.perf_counter(), sent_ms, ev["type"]))
                except TimeoutError:
                    pass
        quiet_until = time.perf_counter() + 8
        while time.perf_counter() < quiet_until:
            try:
                ev = json.loads(ws.recv(timeout=0.5))
            except TimeoutError:
                continue
            log.append((time.perf_counter(), sent_ms, ev["type"]))
            if ev["type"] not in AUDIO_DELTA:
                quiet_until = max(quiet_until, time.perf_counter() + 4)
            else:
                quiet_until = max(quiet_until, time.perf_counter() + 2)
    rows = [(w - t0, ms, t) for w, ms, t in log]
    return rows, (sent_end_wall or time.perf_counter()) - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--tts", type=Path, required=True)
    parser.add_argument("--atd", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--scratch",
        type=Path,
        required=True,
        help="directory for the throwaway server home",
    )
    parser.add_argument(
        "--tail", type=float, default=4.0, help="seconds of trailing silence"
    )
    parser.add_argument("--pace", type=float, default=1.0, help="1 = real time")
    args = parser.parse_args()

    from covaudit_session import Srv

    pcm = load_pcm24k(args.wav)
    home = Path(tempfile.mkdtemp(prefix="atd-rt-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    for m in (args.chat, args.asr, args.tts):
        (mdir / m.name).symlink_to(m)
    token = "atd-run-token"
    srv = Srv(
        str(args.chat),
        str(HERE.parents[1] / "python"),
        home,
        home / "server.log",
        [
            "YUNSHU_APC_DISK=0",
            f"YUNSHU_AUTH_TOKEN={token}",
            f"YUNSHU_REALTIME_TURN_MODEL={args.atd}",
        ],
        models_dir=str(mdir),
        token=token,
    )
    result = {}
    failed = []
    try:
        srv.wait_ready()
        import httpx

        for m in (args.chat, args.asr, args.tts):
            r = httpx.post(
                f"{srv.url}/v1/models/load",
                json={"model": m.name},
                headers={"Authorization": f"Bearer {token}"},
                timeout=900,
            )
            if r.status_code != 200:
                raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:200]}")
        for mode in ("semantic_vad", "server_vad"):
            rows, end_wall = run_mode(
                srv.url, token, args.chat.name, mode, pcm, args.tail, args.pace
            )
            result[mode] = summarize(rows, sent_end_wall=end_wall)
            result[mode]["timeline"] = [
                (round(w, 2), ms, t) for w, ms, t in rows if t not in AUDIO_DELTA
            ]
            if result[mode]["errors"] or not result[mode]["responses"]:
                failed.append(mode)
        log = (home / "server.log").read_text(errors="replace")
        result["atd_loaded_in_log"] = "Realtime turn model loaded" in log
    finally:
        srv.kill()
    args.out.write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {
                k: (v if k == "atd_loaded_in_log" else v["turns"])
                for k, v in result.items()
            },
            indent=1,
        )
    )
    if failed:
        raise SystemExit(f"modes with errors or no response: {failed}")


if __name__ == "__main__":
    main()
