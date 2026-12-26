"""Fish S2 Pro on a throwaway server: whole and streamed speech, a cloned voice, two clients at once.

Reported per request: first audio, total time, seconds of audio, RTF, and the character error rate of what an ASR
model hears. The clone's reference is this run's own first reply with its words. The server is always killed. A
failed request, or a reply the ASR cannot match, ends the run.
"""

import argparse
import base64
import concurrent.futures
import io
import json
import sys
import tempfile
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PLAIN = "The keeper climbed the stairs at dusk and lit the lamp for the boats outside."
CLONE = "Please hold the line, somebody will answer your question in a moment."
# simplified: the recogniser writes simplified, and a traditional reference counts each such character as an error
CHINESE = "今天下午三点，我们在图书馆门口集合，然后一起去看展览。"
PAIR = (
    "The first caller would like to know when the museum opens on Saturday morning.",
    "The second caller asks whether the evening tour can still be booked for four people.",
)
LIMIT = 0.25  # above this the reply is not the text: the run stops at the first request


def seconds_of(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / w.getframerate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from drama3_run import cer, speak, transcribe, wav_bytes

    args.out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="s2-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    for m in (args.tts, args.asr):
        (mdir / m.name).symlink_to(m.resolve())
    token = "s2-run-token"
    srv = Srv(
        str(args.tts),
        args.src,
        home,
        home / "server.log",
        [f"YUNSHU_AUTH_TOKEN={token}"],
        models_dir=str(mdir),
        token=token,
    )
    result: dict = {}
    try:
        srv.wait_ready()
        headers = {"Authorization": f"Bearer {token}"}
        with httpx.Client(headers=headers, timeout=900) as client:
            for m in (args.tts, args.asr):
                r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                if r.status_code != 200:
                    raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:300]}")

            def body(text, **extra):
                return {"model": args.tts.name, "input": text, "seed": 5, **extra}

            def whole(name, text, **extra):
                start = time.perf_counter()
                r = client.post(
                    f"{srv.url}/v1/audio/speech",
                    json=body(text, response_format="wav", **extra),
                )
                if r.status_code != 200:
                    raise RuntimeError(f"{name}: {r.status_code} {r.text[:300]}")
                total = time.perf_counter() - start
                audio = seconds_of(r.content)
                (args.out / f"{name}.wav").write_bytes(r.content)
                row = {
                    "total_s": round(total, 3),
                    "audio_s": round(audio, 3),
                    "rtf": round(total / audio, 3),
                }
                return row, r.content

            def streamed(name, text, **extra):
                row = speak(client, srv.url, body(text, **extra))
                wav = wav_bytes(row.pop("pcm"), row.pop("rate"))
                (args.out / f"{name}.wav").write_bytes(wav)
                return row, wav

            def judge(name, row, wav, text, language="en"):
                heard = transcribe(client, srv.url, args.asr.name, wav, language)
                row.update(cer=round(cer(text, heard), 4), heard=heard[-200:])
                result[name] = row
                print(json.dumps({name: row}, ensure_ascii=False), flush=True)
                if row["cer"] > LIMIT:
                    raise RuntimeError(f"{name}: CER {row['cer']}")

            judge("first_whole", *whole("first_whole", PLAIN), PLAIN)
            judge("plain_whole", *whole("plain_whole", PLAIN), PLAIN)
            reference = (args.out / "plain_whole.wav").read_bytes()
            judge("plain_streamed", *streamed("plain_streamed", PLAIN), PLAIN)
            judge("chinese", *streamed("chinese", CHINESE), CHINESE, "zh")
            clone = {
                "ref_audio": base64.b64encode(reference).decode(),
                "ref_text": PLAIN,
            }
            judge("clone_whole", *whole("clone_whole", CLONE, **clone), CLONE)
            judge("clone_streamed", *streamed("clone_streamed", CLONE, **clone), CLONE)
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                jobs = [
                    pool.submit(streamed, f"pair{i}", t) for i, t in enumerate(PAIR)
                ]
                done = [j.result() for j in jobs]
            for i, (row, wav) in enumerate(done):
                judge(f"pair{i}", row, wav, PAIR[i])
    finally:
        srv.kill()
        (args.out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1)
        )
        (args.out / "server.log").write_bytes(
            (home / "server.log").read_bytes()[-200_000:]
        )


if __name__ == "__main__":
    main()
