"""Drama-3 reads text aloud in several languages; two ASR models transcribe each clip (SPEC-60 Fish evals).

Per language: character error rate of each judge (mean and worst sentence), and seconds of audio per character,
which shows a cut-off or a loop. No independent reference implementation of Drama-3 is installed here, so the
numbers stand by themselves. The clips are kept for listening and are never used as training data.

The server is always killed. A failed request ends the run; a high error rate is a result, not a failure.
"""

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TEXTS = {
    "en": (
        "The meeting moved to Thursday afternoon, so please bring the printed report.",
        "Could you tell me where the nearest train station is?",
        "She sold seashells by the seashore while the tide was coming in.",
        "Our flight leaves at seven forty five, and the gate closes twenty minutes earlier.",
        "Although it rained all week, the garden has never looked better than it does today. We walked "
        "slowly along the river, counted the boats, and stopped for coffee at the old bakery before going home.",
    ),
    "zh": (
        "会议改到了星期四下午，请记得带上打印好的报告。",
        "请问最近的火车站怎么走？",
        "今天天气很好，我们一起去公园散步吧。",
        "他昨天晚上写完了作业，然后看了一会儿书才睡觉。",
        "虽然下了整整一个星期的雨，花园却从来没有像今天这么漂亮。我们沿着河边慢慢走，数了数船，回家之前在老面包店喝了一杯咖啡。",
    ),
    "ja": (
        "会議は木曜日の午後に変更されたので、印刷した資料を持ってきてください。",
        "一番近い駅はどこか教えていただけますか。",
        "今日はとてもいい天気なので、一緒に公園を散歩しましょう。",
    ),
    "ko": (
        "회의가 목요일 오후로 변경되었으니 인쇄한 보고서를 가져오세요.",
        "가장 가까운 기차역이 어디인지 알려 주시겠어요?",
        "오늘 날씨가 정말 좋으니 함께 공원을 산책합시다.",
    ),
    "es": (
        "La reunión se ha trasladado al jueves por la tarde, así que traigan el informe impreso.",
        "¿Podría decirme dónde está la estación de tren más cercana?",
        "Hace muy buen tiempo hoy, vamos a dar un paseo por el parque.",
    ),
    "fr": (
        "La réunion a été déplacée à jeudi après-midi, apportez donc le rapport imprimé.",
        "Pourriez-vous me dire où se trouve la gare la plus proche ?",
        "Il fait très beau aujourd'hui, allons nous promener dans le parc.",
    ),
    "de": (
        "Das Treffen wurde auf Donnerstagnachmittag verschoben, bitte bringen Sie den gedruckten Bericht mit.",
        "Können Sie mir sagen, wo der nächste Bahnhof ist?",
        "Heute ist das Wetter sehr schön, lass uns im Park spazieren gehen.",
    ),
}


def summarize(rows: list[dict], judges: list[str]) -> dict:
    out = {}
    for lang in dict.fromkeys(r["lang"] for r in rows):
        mine = [r for r in rows if r["lang"] == lang]
        out[lang] = {
            "sentences": len(mine),
            "s_per_char": round(statistics.median(r["s_per_char"] for r in mine), 3),
            "worst_s_per_char": round(max(r["s_per_char"] for r in mine), 3),
        } | {
            judge: {
                "cer": round(statistics.mean(r["cer"][judge] for r in mine), 4),
                "worst": round(max(r["cer"][judge] for r in mine), 4),
            }
            for judge in judges
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drama", type=Path, required=True)
    parser.add_argument("--asr", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from drama3_run import cer, normalize, speak, transcribe, wav_bytes

    args.out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="readaloud-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    for m in (args.drama, *args.asr):
        (mdir / m.name).symlink_to(m.resolve())
    token = "readaloud-token"
    srv = Srv(
        str(args.drama),
        args.src,
        home,
        home / "server.log",
        [f"YUNSHU_AUTH_TOKEN={token}"],
        models_dir=str(mdir),
        token=token,
    )
    rows: list[dict] = []
    judges = [a.name for a in args.asr]
    try:
        srv.wait_ready()
        headers = {"Authorization": f"Bearer {token}"}
        with httpx.Client(headers=headers, timeout=900) as client:
            for m in (args.drama, *args.asr):
                r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                if r.status_code != 200:
                    raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:300]}")
            for lang, texts in TEXTS.items():
                for i, text in enumerate(texts):
                    body = {"model": args.drama.name, "input": text, "seed": 7 + i}
                    row = speak(client, srv.url, body)
                    wav = wav_bytes(row.pop("pcm"), row.pop("rate"))
                    (args.out / f"{lang}-{i}.wav").write_bytes(wav)
                    heard = {
                        a.name: transcribe(client, srv.url, a.name, wav, lang)
                        for a in args.asr
                    }
                    row.update(
                        lang=lang,
                        text=text,
                        heard=heard,
                        cer={k: round(cer(text, v), 4) for k, v in heard.items()},
                        s_per_char=round(row["audio_s"] / len(normalize(text)), 3),
                    )
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        srv.kill()
        summary = summarize(rows, judges)
        (args.out / "result.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1)
        )
        (args.out / "server.log").write_bytes(
            (home / "server.log").read_bytes()[-200_000:]
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
