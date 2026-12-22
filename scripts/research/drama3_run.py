"""Measure Fish Drama-3 on a throwaway server: /v1/audio/speech (first audio, real-time factor), voice cloning
from the checkpoint's own first output, and the Realtime output path; every clip is transcribed by the served ASR
model in the same run. With --atd the Fish turn detector is loaded too (the memory case).

The server is always killed (SIGKILL on its process group). The first failing request ends the run, and a
transcript further than --max-cer from its text makes the exit nonzero.
"""

import argparse
import base64
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TEXTS = {
    "en": "The meeting moved to Thursday afternoon, so please bring the printed report with you.",
    "zh": "会议改到了星期四下午，请记得带上打印好的报告。",
}
CLONE_TEXTS = {
    "en": "I will water the plants tonight and lock the back door before I leave.",
    "zh": "今天晚上我来浇花，走之前会把后门锁好。",
}
REALTIME_PROMPTS = {
    "en": "Say this sentence and nothing else: The train leaves at nine tomorrow.",
    "zh": "请只说这一句话，不要说别的：明天早上九点出发。",
}


def normalize(text: str) -> str:
    """Letters and digits only, lower case; Traditional and punctuation differences are not speech errors."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\[[^\]]*\]|<[^>]*>", "", text)
    return "".join(c for c in text if c.isalnum())


def cer(expected: str, heard: str) -> float:
    a, b = normalize(expected), normalize(heard)
    if not a:
        return 0.0 if not b else 1.0
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (ca != cb))
    return row[-1] / len(a)


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def sse_events(lines):
    for line in lines:
        if line.startswith("data: ") and line != "data: [DONE]":
            yield json.loads(line[6:])


def speak(client, url, body) -> dict:
    """One /v1/audio/speech/stream request: PCM plus first-audio and total seconds."""
    start = time.perf_counter()
    first, rate, pcm, done = None, 0, b"", False
    with client.stream("POST", f"{url}/v1/audio/speech/stream", json=body) as r:
        if r.status_code != 200:
            raise RuntimeError(f"speech: {r.status_code} {r.read()[:300]!r}")
        for ev in sse_events(r.iter_lines()):
            if ev["type"] == "header":
                rate = ev["sample_rate"]
            elif ev["type"] == "audio":
                first = first or time.perf_counter() - start
                pcm += base64.b64decode(ev["audio"])
            elif ev["type"] == "done":
                done = True
            else:
                raise RuntimeError(f"speech stream: {ev}")
    elapsed = time.perf_counter() - start
    if not (done and pcm and rate):
        raise RuntimeError("speech stream ended without audio and a done event")
    seconds = len(pcm) / (2 * rate)
    return {
        "pcm": pcm,
        "rate": rate,
        "first_audio_ms": round(first * 1000),
        "total_s": round(elapsed, 3),
        "audio_s": round(seconds, 3),
        "rtf": round(elapsed / seconds, 3),
    }


def transcribe(client, url, model, wav: bytes, language: str) -> str:
    r = client.post(
        f"{url}/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"model": model, "language": language},
    )
    if r.status_code != 200:
        raise RuntimeError(f"transcribe: {r.status_code} {r.text[:300]}")
    return r.json()["text"]


def realtime_turn(url, token, model, prompt, turn_detection) -> dict:
    """One text question over /v1/realtime, answered in audio (24 kHz PCM16)."""
    from websockets.sync.client import connect

    with connect(
        f"{url.replace('http', 'ws')}/v1/realtime?model={model}",
        additional_headers={"Authorization": f"Bearer {token}"},
        max_size=None,
    ) as ws:
        ev = json.loads(ws.recv(timeout=60))
        if ev["type"] != "session.created":
            raise RuntimeError(f"realtime: {ev}")
        session = {"type": "realtime", "output_modalities": ["audio"]}
        if turn_detection:
            session["audio"] = {"input": {"turn_detection": {"type": turn_detection}}}
        ws.send(json.dumps({"type": "session.update", "session": session}))
        item = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": prompt}],
        }
        ws.send(json.dumps({"type": "conversation.item.create", "item": item}))
        start = time.perf_counter()
        ws.send(json.dumps({"type": "response.create"}))
        first, text_done, pcm, said = None, None, b"", ""
        while True:
            ev = json.loads(ws.recv(timeout=300))
            kind = ev["type"]
            if kind == "error":
                raise RuntimeError(f"realtime: {ev['error']}")
            if kind == "response.output_audio.delta":
                first = first or time.perf_counter() - start
                pcm += base64.b64decode(ev["delta"])
            elif kind == "response.output_audio_transcript.delta":
                said += ev["delta"]
            elif kind == "response.output_audio_transcript.done":
                text_done = time.perf_counter() - start
            elif kind == "response.done":
                break
    if not pcm:
        raise RuntimeError(
            f"realtime: no audio (status {ev['response'].get('status')})"
        )
    total = time.perf_counter() - start
    return {
        "pcm": pcm,
        "said": said,
        "first_audio_ms": round(first * 1000),
        "text_done_ms": None if text_done is None else round(text_done * 1000),
        "total_s": round(total, 3),
        "audio_s": round(len(pcm) / 48000, 3),
    }


def footprint(pid: int) -> str:
    out = subprocess.run(
        ["/usr/bin/footprint", "-p", str(pid)], capture_output=True, text=True
    ).stdout
    found = re.search(r"Footprint:\s*([\d.]+\s*[KMG]B)", out)
    return found.group(1) if found else "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drama", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--atd", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--max-cer", type=float, default=0.2)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv

    args.out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="drama3-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    for m in (args.drama, args.asr, args.chat):
        (mdir / m.name).symlink_to(m.resolve())
    token = "drama3-run-token"
    sets = ["YUNSHU_APC_DISK=0", f"YUNSHU_AUTH_TOKEN={token}"]
    if args.atd:
        sets.append(f"YUNSHU_REALTIME_TURN_MODEL={args.atd}")
    srv = Srv(
        str(args.chat),
        args.src,
        home,
        home / "server.log",
        sets,
        models_dir=str(mdir),
        token=token,
    )
    result, bad = {"footprint": {}, "clips": []}, []
    headers = {"Authorization": f"Bearer {token}"}

    def report(name, lang, text, row):
        wav = wav_bytes(row.pop("pcm"), row.pop("rate", 24000))
        (args.out / f"{name}.wav").write_bytes(wav)
        heard = transcribe(client, srv.url, args.asr.name, wav, lang)
        row.update(
            name=name, expected=text, heard=heard, cer=round(cer(text, heard), 3)
        )
        result["clips"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if row["cer"] > args.max_cer:
            bad.append(name)
        return wav

    try:
        srv.wait_ready()
        with httpx.Client(headers=headers, timeout=900) as client:
            for m in (args.drama, args.asr, args.chat):
                start = time.perf_counter()
                r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                if r.status_code != 200:
                    raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:300]}")
                result.setdefault("load_s", {})[m.name] = round(
                    time.perf_counter() - start, 1
                )
            result["footprint"]["loaded"] = footprint(srv.proc.pid)
            own = {}
            for lang, text in TEXTS.items():
                for turn in ("first", "second"):
                    body = {"model": args.drama.name, "input": text, "seed": 7}
                    wav = report(
                        f"speech-{lang}-{turn}",
                        lang,
                        text,
                        speak(client, srv.url, body),
                    )
                    own[lang] = (wav, text)
            for lang, text in CLONE_TEXTS.items():
                ref, ref_text = own[lang]
                body = {
                    "model": args.drama.name,
                    "input": text,
                    "seed": 7,
                    "ref_audio": base64.b64encode(ref).decode(),
                    "ref_text": ref_text,
                }
                for turn in ("first", "second"):
                    report(
                        f"clone-{lang}-{turn}",
                        lang,
                        text,
                        speak(client, srv.url, body),
                    )
            result["footprint"]["after_speech"] = footprint(srv.proc.pid)
            td = "semantic_vad" if args.atd else None
            for lang, prompt in REALTIME_PROMPTS.items():
                row = realtime_turn(srv.url, token, args.chat.name, prompt, td)
                said = row.pop("said")
                report(f"realtime-{lang}", lang, said, row)
            result["footprint"]["after_realtime"] = footprint(srv.proc.pid)
        log = (home / "server.log").read_text(errors="replace")
        result["atd_loaded_in_log"] = "Realtime turn model loaded" in log
    finally:
        srv.kill()
        (args.out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1)
        )
        with (home / "server.log").open("rb") as f:
            (args.out / "server.log").write_bytes(f.read()[-200_000:])
    print(json.dumps(result["footprint"]), "atd", result["atd_loaded_in_log"])
    if bad:
        raise SystemExit(f"transcripts further than {args.max_cer} CER: {bad}")


if __name__ == "__main__":
    main()
