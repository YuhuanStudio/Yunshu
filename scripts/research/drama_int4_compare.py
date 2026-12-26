"""Two Drama-3 4 bit checkpoints on the same texts and seeds: character error rate (ASR), speed, seconds of audio.

A throwaway server per checkpoint, streamed speech. The server is always killed. A failed request ends the run.
"""

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TEXTS = (
    (
        "en",
        "The keeper climbed the stairs at dusk and lit the lamp for the boats outside.",
    ),
    (
        "en",
        "Your order number is four seven two nine, and it will arrive on Thursday, March the third.",
    ),
    (
        "en",
        "She sells seashells by the seashore, while the sixth sheikh's sheep sleeps soundly.",
    ),
    (
        "en",
        "Before we begin, please silence your phone, find a seat near the front, and keep the aisle clear.",
    ),
    ("zh", "今天下午三點，我們在圖書館門口集合，然後一起去看展覽。"),
    ("zh", "這班列車即將進站，請往月台內側移動，並讓車上的旅客先下車。"),
    ("ja", "明日の朝は雨になるそうなので、傘を忘れずに持って出かけてください。"),
    ("es", "La reunión empieza a las diez y terminará antes de la hora de comer."),
)


def summary(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "cer_mean": round(statistics.mean(r["cer"] for r in rows), 4),
        "cer_worst": round(max(r["cer"] for r in rows), 4),
        "over_10pct": sum(r["cer"] > 0.1 for r in rows),
        "rtf_median": round(statistics.median(r["rtf"] for r in rows), 3),
        "first_audio_ms_median": round(
            statistics.median(r["first_audio_ms"] for r in rows)
        ),
        "audio_s_total": round(sum(r["audio_s"] for r in rows), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from drama3_run import cer, speak, transcribe, wav_bytes

    args.out.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    for model in args.models:
        home = Path(tempfile.mkdtemp(prefix="int4-", dir=args.scratch))
        mdir = home / "models"
        mdir.mkdir()
        for m in (model, args.asr):
            (mdir / m.name).symlink_to(m.resolve())
        token = "int4-compare-token"
        srv = Srv(
            str(model),
            args.src,
            home,
            home / "server.log",
            [f"YUNSHU_AUTH_TOKEN={token}"],
            models_dir=str(mdir),
            token=token,
        )
        rows: list[dict] = []
        try:
            srv.wait_ready()
            headers = {"Authorization": f"Bearer {token}"}
            with httpx.Client(headers=headers, timeout=900) as client:
                for m in (model, args.asr):
                    r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                    if r.status_code != 200:
                        raise RuntimeError(
                            f"load {m.name}: {r.status_code} {r.text[:300]}"
                        )
                speak(client, srv.url, {"model": model.name, "input": "Hello there."})
                for seed in range(args.seeds):
                    for i, (language, text) in enumerate(TEXTS):
                        body = {"model": model.name, "input": text, "seed": 5 + seed}
                        row = speak(client, srv.url, body)
                        wav = wav_bytes(row.pop("pcm"), row.pop("rate"))
                        if seed == 0:
                            (args.out / f"{model.name}-{i}.wav").write_bytes(wav)
                        heard = transcribe(
                            client, srv.url, args.asr.name, wav, language
                        )
                        row.update(
                            text=i,
                            seed=seed,
                            cer=round(cer(text, heard), 4),
                            heard=heard,
                        )
                        rows.append(row)
                        print(
                            json.dumps({model.name: row}, ensure_ascii=False),
                            flush=True,
                        )
            result[model.name] = {"summary": summary(rows), "rows": rows}
            (args.out / "result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1)
            )
            print(json.dumps({model.name: result[model.name]["summary"]}), flush=True)
        finally:
            srv.kill()


if __name__ == "__main__":
    main()
