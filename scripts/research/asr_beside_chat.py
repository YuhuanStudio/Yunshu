"""Chat tokens with and without a transcription running, on one real server (B-567), under gpuq.

    python scripts/research/asr_beside_chat.py <tree> <chat model> <asr model> <clips.jsonl> <port>

The server runs the code of ``<tree>``. The chat model decodes one long reply after another: its characters per second
alone, then while clips are transcribed one after another, and the clips' latency meanwhile. The server is killed on
every exit path; exits nonzero when either side gives nothing.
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

import json
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from live_transcript_probe import Chat, rate_between
from media_smoke import Server, check_port

WINDOW = 15.0


def kept(alone: float, beside: float) -> float:
    """Percent of the chat's speed that stays while transcribing."""
    if alone <= 0:
        raise RuntimeError("the chat model wrote nothing alone")
    return round(100 * beside / alone, 1)


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(__doc__)
        return 2
    tree, chat, asr = Path(argv[0]), Path(argv[1]), Path(argv[2])
    clips = [json.loads(x)["file"] for x in Path(argv[3]).read_text().splitlines()][:20]
    port = check_port(int(argv[4]))
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp, "models")
        models.mkdir()
        for d in (chat, asr):
            (models / d.name).symlink_to(d)
        log = Path(tmp, "server.log")
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [sys.executable, "-m", "yunshu_cli", "serve", "--models-dir"]
                + [str(models), "--host", "127.0.0.1", "-p", str(port)],
                env=_hermetic.server_env(
                    declared=dict(
                        _hermetic.scrub()[0],
                        PYTHONPATH=str(tree / "python"),
                        YUNSHU_AUTH_DISABLED="1",
                        HOME=tmp,
                    )
                ),
                cwd=tmp,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        server = Server(port)
        ok = False
        reply = None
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
            for d in (chat, asr):
                code, raw = server.call("/v1/models/load", {"model": d.name})
                if code != 200:
                    raise RuntimeError(f"load {d.name}: {code} {raw[:200]!r}")

            def transcribe(path: str) -> float:
                t0 = time.time()
                code, raw = server.upload(
                    "/v1/audio/transcriptions",
                    {"model": asr.name},
                    "a.wav",
                    Path(path).read_bytes(),
                )
                if code != 200 or not json.loads(raw).get("text", "").strip():
                    raise RuntimeError(f"transcription: {code} {raw[:200]!r}")
                return time.time() - t0

            for path in clips[:3]:
                transcribe(path)
            alone_latency = [transcribe(p) for p in clips]
            reply = Chat(server.base, chat.name, "beside")
            reply.wait_first()
            time.sleep(3)
            t0 = time.time()
            time.sleep(WINDOW)
            alone = rate_between(reply.marks, t0, t0 + WINDOW)
            beside_latency, i = [], 0
            t1 = time.time()
            while time.time() < t1 + WINDOW:
                beside_latency.append(transcribe(clips[i % len(clips)]))
                i += 1
            t2 = time.time()
            reply.wait_alive(t2)
            beside = rate_between(reply.marks, t1, t2)
            print(
                f"BESIDE tree={tree.name} chat_alone={alone} chat_beside={beside} kept={kept(alone, beside)}% "
                f"clips={len(beside_latency)} asr_ms_alone={1000 * statistics.median(alone_latency):.0f} "
                f"asr_ms_beside={1000 * statistics.median(beside_latency):.0f}",
                flush=True,
            )
            ok = True
        finally:
            if reply is not None:
                reply.close()
            proc.send_signal(signal.SIGKILL)
            proc.wait()
            if not ok and log.exists():
                print("--- server log tail ---")
                print("\n".join(log.read_text(errors="replace").splitlines()[-60:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
