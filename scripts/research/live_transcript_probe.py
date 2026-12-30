"""Live transcription on a real server, under gpuq (a timing job: --quiet).

    python scripts/research/live_transcript_probe.py <voxtral> <qwen3-asr> <whisper> <kokoro> <chat model> <port>

One sentence is spoken by Kokoro and streamed to a Realtime transcription session at the speed of speech, then
committed. Per transcriber: deltas, first delta after speech starts, last delta and completed after speech ends; the
same while the chat model decodes (its characters per second alone and during the speech). Then the time of one pass
over 1..30 s of audio (/v1/audio/transcriptions, median of 3), and the MLX seconds a live Voxtral session spends per
second of speech (in process, the steps the server runs). The server is killed on every exit path; exits nonzero when a
step gives no evidence.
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

import base64
import io
import json
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from media_smoke import Server, check_port

RATE = 24000
PIECE = RATE // 10 * 2  # 100 ms of PCM16
TEXT = (
    "The quick brown fox jumps over the lazy dog. Then it walks along the river until evening, "
    "counts the boats that pass under the old stone bridge, and goes home before the rain begins."
)
LENGTHS = (1, 2, 5, 10, 20, 30)


def wav_bytes(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return out.getvalue()


def summarize(events: list[tuple[float, str, str]], start: float, end: float) -> dict:
    """``events``: (time, type, text) as received. ``start``/``end``: when speech started and ended."""
    deltas = [(t, x) for t, k, x in events if k.endswith("transcription.delta")]
    done = [(t, x) for t, k, x in events if k.endswith("transcription.completed")]
    if len(done) != 1 or not deltas or not done[0][1].strip():
        raise RuntimeError(f"no transcript: {[k for _, k, _ in events]}")
    return {
        "deltas": len(deltas),
        "before_end": sum(t < end for t, _ in deltas),
        "first_after_start_s": round(deltas[0][0] - start, 2),
        "last_delta_after_end_s": round(deltas[-1][0] - end, 2),
        "completed_after_end_s": round(done[0][0] - end, 2),
        "transcript": done[0][1],
    }


def rate_between(marks: list[tuple[float, int]], start: float, end: float) -> float:
    """Characters per second of the chat reply in [start, end]."""
    inside = [n for t, n in marks if start <= t <= end]
    return round(sum(inside) / (end - start), 1) if end > start else 0.0


def transcribe_live(port: int, model: str, pcm: bytes) -> dict:
    from websockets.sync.client import connect

    url = f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription"
    events: list[tuple[float, str, str]] = []
    failed: list[str] = []
    done = threading.Event()
    ready = threading.Event()
    with connect(url, max_size=None, open_timeout=600) as ws:

        def read() -> None:
            try:
                while not done.is_set():
                    e = json.loads(ws.recv(timeout=600))
                    kind = e.get("type", "")
                    events.append(
                        (
                            time.time(),
                            kind,
                            e.get("delta") or e.get("transcript") or "",
                        )
                    )
                    if kind.endswith("session.updated"):
                        ready.set()
                    if kind == "error" or kind.endswith("transcription.failed"):
                        failed.append(str(e.get("error")))
                    if failed or kind.endswith("transcription.completed"):
                        done.set()
            finally:
                done.set()
                ready.set()

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        ws.send(
            json.dumps(
                {
                    "type": "transcription_session.update",
                    "session": {
                        "input_audio_transcription": {"model": model},
                        "turn_detection": None,
                    },
                }
            )
        )
        if not ready.wait(600):
            raise RuntimeError("no session.updated")
        start = time.time()
        for n, i in enumerate(range(0, len(pcm), PIECE)):
            time.sleep(max(0.0, start + n * 0.1 - time.time()))
            piece = base64.b64encode(pcm[i : i + PIECE]).decode()
            ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": piece}))
        time.sleep(max(0.0, start + len(pcm) / (2 * RATE) - time.time()))
        end = time.time()
        ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        if not done.wait(600) or failed:
            raise RuntimeError(f"transcription failed: {failed}")
    out = summarize(events, start, end)
    out["window"] = (start, end)
    return out


class Chat:
    """Streamed replies one after another in a thread, so the chat model keeps decoding; ``marks`` are
    (time, characters)."""

    def __init__(self, base: str, model: str, label: str):
        self.marks: list[tuple[float, int]] = []
        self.stop = threading.Event()
        self.replies = 0
        self._base, self._model, self._label = base, model, label
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            self.replies += 1
            body = {
                "model": self._model,
                "stream": True,
                "max_tokens": 4000,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": f"Tell a very long story, number {self.replies} "
                        f"of the {self._label} set, about a journey by river.",
                    }
                ],
            }
            req = urllib.request.Request(
                self._base + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                for line in r:
                    if self.stop.is_set():
                        return
                    if not line.startswith(b"data: {"):
                        continue
                    for c in json.loads(line[6:]).get("choices", []):
                        d = c.get("delta", {})
                        n = len(
                            (d.get("content") or "")
                            + (d.get("reasoning_content") or "")
                        )
                        if n:
                            self.marks.append((time.time(), n))

    def wait_first(self) -> None:
        end = time.time() + 600
        while not self.marks:
            if time.time() > end or not self._thread.is_alive():
                raise RuntimeError("the chat model never answered")
            time.sleep(0.1)

    def wait_alive(self, after: float) -> None:
        """The reply must still be going after ``after``: a chunk newer than it."""
        end = time.time() + 30
        while not self.marks or self.marks[-1][0] <= after:
            if time.time() > end or not self._thread.is_alive():
                last = self.marks[-1][0] - after if self.marks else None
                raise RuntimeError(f"the chat reply ended early (last chunk {last} s)")
            time.sleep(0.1)

    def close(self) -> None:
        self.stop.set()
        self._thread.join(30)


def live_cost(path: Path, pcm: bytes) -> float:
    """MLX seconds per second of speech for a session fed 100 ms at a time."""
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    from yunshu_engine.asr_live import Resampler

    model = load_model(str(path))
    import numpy as np

    audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.0
    session = model.create_streaming_session()
    resample = Resampler(RATE, int(session.input_sample_rate))
    spent = 0.0
    said = []
    step = PIECE // 2
    for i in range(0, len(audio) + 1, step):
        last = i + step > len(audio)
        session.feed(resample(audio[i : i + step]))
        if last:
            session.close()
        while not session.done:
            before = len(session.generated)
            t0 = time.perf_counter()
            said += session.step()
            mx.synchronize()
            spent += time.perf_counter() - t0
            if len(session.generated) == before and not last:
                break
        if last:
            break
    if not "".join(said).strip():
        raise RuntimeError("the live session said nothing")
    return round(spent / (len(audio) / RATE), 3)


def main(argv: list[str]) -> int:
    if len(argv) != 6:
        print(__doc__)
        return 2
    dirs = [Path(a) for a in argv[:5]]
    port = check_port(int(argv[5]))
    voxtral, asr, whisper, tts, chat = (d.name for d in dirs)
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp, "models")
        models.mkdir()
        for d in dirs:
            (models / d.name).symlink_to(d)
        log = Path(tmp, "server.log")
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [sys.executable, "-m", "yunshu_cli", "serve", "--models-dir"]
                + [str(models), "--host", "127.0.0.1", "-p", str(port)],
                env=_hermetic.server_env(
                    declared=dict(
                        _hermetic.scrub()[0], YUNSHU_AUTH_DISABLED="1", HOME=tmp
                    )
                ),
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        server = Server(port)
        ok = False
        try:
            end = time.time() + 240
            while True:
                if proc.poll() is not None or time.time() > end:
                    raise RuntimeError("server did not come up")
                try:
                    if server.call("/health", timeout=3)[0] == 200:
                        break
                except OSError:
                    time.sleep(2)
            for name in (voxtral, asr, whisper, tts, chat):
                code, raw = server.call("/v1/models/load", {"model": name})
                if code != 200:
                    raise RuntimeError(f"load {name}: {code} {raw[:200]!r}")
            code, pcm = server.call(
                "/v1/audio/speech",
                {
                    "model": tts,
                    "input": TEXT,
                    "voice": "marin",
                    "response_format": "pcm",
                },
            )
            if code != 200 or len(pcm) < 5 * 2 * RATE:
                raise RuntimeError(f"speech: {code} {len(pcm)} bytes")
            seconds = len(pcm) / (2 * RATE)
            print(f"speech: {seconds:.1f} s", flush=True)
            for name in (voxtral, asr, whisper):
                transcribe_live(port, name, pcm)  # first use compiles kernels
                got = transcribe_live(port, name, pcm)
                got.pop("window")
                print("ALONE", name, json.dumps(got), flush=True)
            for name in (voxtral, asr, whisper):
                reply = Chat(server.base, chat, name)
                try:
                    reply.wait_first()
                    t0 = time.time()
                    time.sleep(8)
                    alone = rate_between(reply.marks, t0, t0 + 8)
                    got = transcribe_live(port, name, pcm)
                    start, stop = got.pop("window")
                    # a reply that ended early would read as a stalled one
                    reply.wait_alive(stop)
                    got["chat_replies"] = reply.replies
                    got["chat_chars_per_s"] = {
                        "alone": alone,
                        "during_speech": rate_between(reply.marks, start, stop),
                    }
                    if not alone:
                        raise RuntimeError("no chat rate")
                    print("BESIDE", name, json.dumps(got), flush=True)
                finally:
                    reply.close()
                time.sleep(2)
            long = pcm
            while len(long) < max(LENGTHS) * 2 * RATE:
                long += pcm
            for name in (asr, whisper, voxtral):
                for t in LENGTHS:
                    clip = wav_bytes(long[: t * 2 * RATE])
                    times = []
                    for _ in range(3):
                        t0 = time.time()
                        code, raw = server.upload(
                            "/v1/audio/transcriptions", {"model": name}, "a.wav", clip
                        )
                        times.append(time.time() - t0)
                        if code != 200:
                            raise RuntimeError(f"{name} {t}s: {code} {raw[:200]!r}")
                    print(
                        f"PASS1 {name} {t}s {statistics.median(times):.3f}", flush=True
                    )
            ok = True
        finally:
            proc.send_signal(signal.SIGKILL)
            proc.wait()
            if not ok and log.exists():
                print("--- server log tail ---")
                print("\n".join(log.read_text(errors="replace").splitlines()[-60:]))
        print(f"LIVECOST {voxtral} {live_cost(dirs[0], pcm)} s per s of speech")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
