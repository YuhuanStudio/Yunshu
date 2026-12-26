"""The same spoken questions over /v1/realtime, heard by the chat model (``input_audio_mode: direct``) and through
the ASR model (``transcript``): right answers and commit-to-first-audio latency, Chinese and English, clean and
with white noise. A model served natively by the omni path is measured that way too (``--native``).

The questions are spoken by the served TTS model (generated here, no recording). One throwaway server per model
and path; it is always killed. A direct turn whose prompt is not longer than the same question's transcript turn
did not carry the audio and ends that model's run. The exit is nonzero when any model could not be measured.
"""

import argparse
import base64
import io
import json
import re
import statistics
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# (language, question, words one of which a right answer holds)
QUESTIONS = (
    ("en", "What is seven plus five?", ("12", "twelve")),
    ("en", "What is the capital city of France?", ("paris",)),
    ("en", "Which day comes right after Monday?", ("tuesday",)),
    ("en", "How many legs does a spider have?", ("8", "eight")),
    ("en", "What color is a ripe banana?", ("yellow",)),
    ("en", "My meeting is at three fifteen. What time is my meeting?", ("3:15", "three fifteen", "quarter past three")),
    ("zh", "七加五等于多少？", ("12", "十二")),
    ("zh", "法国的首都是哪个城市？", ("巴黎",)),
    ("zh", "星期一的下一天是星期几？", ("星期二", "周二", "礼拜二", "星期2")),
    ("zh", "蜘蛛有几条腿？", ("8", "八")),
    ("zh", "熟透的香蕉是什么颜色？", ("黄",)),
    ("zh", "我的会议在三点一刻，请问会议几点开始？", ("3:15", "三点一刻", "三点十五", "3点15", "3点一刻")),
)  # fmt: skip
# questions only the sound answers (a transcript does not say who speaks or in which language): the question's
# language, words, the voice it is spoken in (VoiceDesign's instruct)
SOUND_QUESTIONS = (
    ("sound", "Am I a man or a woman? Answer in one word.", ("woman", "female"), "A young woman's voice"),
    ("sound", "Am I a man or a woman? Answer in one word.", ("man", "male"), "An old man with a deep voice"),
    ("sound", "请问我是男的还是女的？一个字回答。", ("女", "woman", "female"), "A young woman's voice"),
    ("sound", "请问我是男的还是女的？一个字回答。", ("男", "man", "male"), "An old man with a deep voice"),
    ("sound", "这句话我是用什么语言说的？Answer in English.", ("chinese", "mandarin"), "A young woman's voice"),
    ("sound", "Which language am I speaking? 请用中文回答。", ("英语", "英文"), "A young woman's voice"),
)  # fmt: skip
NOISE_SNR_DB = 5.0


def right(answer: str, words) -> bool:
    """A Latin word counts as a whole word ("man" is not found in "woman"), anything else anywhere."""
    text = answer.lower()
    return any(
        re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text)
        if w[0].isascii()
        else w in text
        for w in words
    )


def add_noise(pcm: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """``pcm`` (float) with white noise ``snr_db`` under its own power."""
    power = float(np.mean(pcm**2)) / 10 ** (snr_db / 10)
    noise = np.random.default_rng(seed).normal(0, power**0.5, len(pcm))
    return np.clip(pcm + noise, -1, 1).astype(np.float32)


def pcm24(wav: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        rate = w.getframerate()
    x = x.astype(np.float32) / 32768
    n = int(len(x) * 24000 / rate)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(
        np.float32
    )


def as_bytes(pcm: np.ndarray) -> bytes:
    return (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()


def ask(url, token, model, mode, pcm: bytes) -> dict:
    from websockets.sync.client import connect

    with connect(
        f"{url.replace('http', 'ws')}/v1/realtime?model={model}",
        additional_headers={"Authorization": f"Bearer {token}"},
        max_size=None,
    ) as ws:
        ev = json.loads(ws.recv(timeout=60))
        if ev["type"] != "session.created":
            raise RuntimeError(f"realtime: {ev}")
        session = {
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": "Answer in one short sentence, in the language of the question.",
            "max_output_tokens": 1024,
            "audio": {"input": {"turn_detection": None}},
        }
        if mode != "native":
            session["input_audio_mode"] = mode
        ws.send(json.dumps({"type": "session.update", "session": session}))
        for i in range(0, len(pcm), 4800):
            chunk = base64.b64encode(pcm[i : i + 4800]).decode()
            ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": chunk}))
        start = time.perf_counter()
        ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        ws.send(json.dumps({"type": "response.create"}))
        first, answer = None, ""
        while True:
            ev = json.loads(ws.recv(timeout=300))
            kind = ev["type"]
            if kind == "error":
                raise RuntimeError(f"realtime: {ev['error']}")
            if kind == "response.output_audio.delta":
                first = first or time.perf_counter() - start
            elif kind == "response.output_audio_transcript.delta":
                answer += ev["delta"]
            elif kind == "response.done":
                break
    response = ev["response"]
    if first is None or response.get("status") != "completed":
        raise RuntimeError(f"no spoken reply: {response.get('status')} {answer!r}")
    return {
        "first_audio_ms": round(first * 1000),
        "input_tokens": (response.get("usage") or {}).get("input_tokens"),
        "answer": answer,
    }


def summary(rows: list[dict]) -> dict:
    out = {}
    for row in rows:
        key = f"{row['mode']} {row['lang']} {row['noise']}"
        out.setdefault(key, []).append(row)
    return {
        key: {
            "right": sum(r["right"] for r in got),
            "of": len(got),
            "failed": sum(bool(r.get("failed")) for r in got),
            "first_audio_ms_median": statistics.median(
                [r["first_audio_ms"] for r in got if not r.get("failed")] or [0]
            ),
        }
        for key, got in out.items()
    }


def serve(args, model: Path, omni: str):
    from covaudit_session import Srv

    home = Path(tempfile.mkdtemp(prefix="modes-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    for m in (model, args.asr, args.tts):
        (mdir / m.name).symlink_to(m.resolve())
    srv = Srv(
        str(model),
        args.src,
        home,
        home / "server.log",
        [
            "YUNSHU_APC_DISK=0",
            "YUNSHU_AUTH_TOKEN=modes-token",
            f"YUNSHU_REALTIME_OMNI={omni}",
        ],
        models_dir=str(mdir),
        token="modes-token",
    )
    return srv, home


def speak_questions(client, url, tts: str) -> list[np.ndarray]:
    clips = []
    for _, text, _, *voice in (*QUESTIONS, *SOUND_QUESTIONS):
        body = {"model": tts, "input": text}
        if voice:
            body["instruct"] = voice[0]
        r = client.post(
            f"{url}/v1/audio/speech", json={**body, "response_format": "wav"}
        )
        if r.status_code != 200:
            raise RuntimeError(f"speech: {r.status_code} {r.text[:300]}")
        clips.append(pcm24(r.content))
    return clips


def measure(args, model: Path, modes: list[str], omni: str, clips: dict, rows: list):
    import httpx

    srv, home = serve(args, model, omni)
    try:
        srv.wait_ready()
        headers = {"Authorization": "Bearer modes-token"}
        with httpx.Client(headers=headers, timeout=900) as client:
            for m in (args.asr, args.tts, model):
                r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                if r.status_code != 200:
                    raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:300]}")
            if not clips:
                spoken = speak_questions(client, srv.url, args.tts.name)
                for i, pcm in enumerate(spoken):
                    clips[i, "clean"] = pcm
                    clips[i, "noisy"] = add_noise(pcm, NOISE_SNR_DB, i)
                for (i, noise), pcm in clips.items():  # what was asked, to rerun a turn
                    with wave.open(str(args.out / f"q{i:02d}-{noise}.wav"), "wb") as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(24000)
                        w.writeframes(as_bytes(pcm))
        for mode in modes:  # one turn first: the first use of a path is not timed
            ask(srv.url, "modes-token", model.name, mode, as_bytes(clips[0, "clean"]))
        for i, (lang, question, words, *_) in enumerate((*QUESTIONS, *SOUND_QUESTIONS)):
            for noise in ("clean",) if lang == "sound" else ("clean", "noisy"):
                tokens = {}
                for mode in modes:
                    try:
                        row = ask(
                            srv.url,
                            "modes-token",
                            model.name,
                            mode,
                            as_bytes(clips[i, noise]),
                        )
                    except RuntimeError as e:
                        if "no spoken reply" not in str(e):
                            raise
                        row = {
                            "first_audio_ms": 0,
                            "input_tokens": None,
                            "answer": str(e)[:300],
                            "failed": True,
                        }
                    tokens[mode] = row["input_tokens"]
                    row.update(
                        model=model.name,
                        mode=mode,
                        lang=lang,
                        noise=noise,
                        question=question,
                        right=right(row["answer"], words),
                    )
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                if (
                    None not in tokens.values()
                    and "direct" in tokens
                    and not tokens["direct"] > tokens["transcript"]
                ):
                    raise RuntimeError(f"the direct turn carried no audio: {tokens}")
    finally:
        srv.kill()
        log = (home / "server.log").read_bytes()[-200_000:]
        (args.out / f"{model.name}.{omni}.log").write_bytes(log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument(
        "--native", action="append", default=[], help="name also measured natively"
    )
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--tts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, clips, failed = [], {}, []
    for model in args.models:
        runs = [(["direct", "transcript"], "off")]
        if model.name in args.native:
            runs.append((["native"], "on"))
        for modes, omni in runs:
            try:
                measure(args, model, modes, omni, clips, rows)
            except Exception as e:  # noqa: BLE001 - the other models are still measured
                failed.append(f"{model.name} {modes}: {e}")
                print(f"FAILED {failed[-1]}", flush=True)
            result = {
                "summary": {
                    m: summary([r for r in rows if r["model"] == m])
                    for m in {r["model"] for r in rows}
                },
                "failed": failed,
                "rows": rows,
            }
            (args.out / "result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1)
            )
    for name, got in (result["summary"]).items():
        print(name, json.dumps(got), flush=True)
    if failed:
        raise SystemExit(f"not measured: {failed}")


if __name__ == "__main__":
    main()
