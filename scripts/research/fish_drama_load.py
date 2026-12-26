"""Drama-3 under load on a throwaway server (SPEC-60): a text that speaks for over a minute, and two clients at once.

Reported: first audio and total time of each request, seconds of audio, and the character error rate of what an
ASR model hears (a cut-off or a loop shows there and in the seconds). The model speaks one request at a time, so
the second of two concurrent clients waits: its first audio says for how long.

The server is always killed. A failed request ends the run.
"""

import argparse
import concurrent.futures
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SENTENCE = (
    "Station number {}: the train waits here for a moment, the doors open on the left side, and passengers may "
    "change to the green line."
)
LONG = " ".join(SENTENCE.format(i) for i in range(1, 13))
PAIR = (
    "The first caller would like to know when the museum opens on Saturday morning.",
    "The second caller asks whether the evening tour can still be booked for four people.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drama", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from drama3_run import cer, speak, transcribe, wav_bytes

    args.out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="load-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    for m in (args.drama, args.asr):
        (mdir / m.name).symlink_to(m.resolve())
    token = "drama-load-token"
    srv = Srv(
        str(args.drama),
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
            for m in (args.drama, args.asr):
                r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                if r.status_code != 200:
                    raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:300]}")

            def say(name, text):
                body = {"model": args.drama.name, "input": text, "seed": 5}
                row = speak(client, srv.url, body)
                wav = wav_bytes(row.pop("pcm"), row.pop("rate"))
                (args.out / f"{name}.wav").write_bytes(wav)
                return row, wav

            def judge(name, row, wav, text):
                heard = transcribe(client, srv.url, args.asr.name, wav, "en")
                row.update(cer=round(cer(text, heard), 4), heard=heard[-200:])
                result[name] = row
                print(json.dumps({name: row}), flush=True)

            say("warm", "Hello there.")
            judge("long", *say("long", LONG), LONG)
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(say, f"pair{i}", t) for i, t in enumerate(PAIR)]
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
