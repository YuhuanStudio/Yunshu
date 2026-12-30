"""Isolated HTTP spoken-answer qualification, run by the lead through gpuq.

Generation: --model CHECKPOINT --out RUN [--qualify-tts-config]
Readback (a separate one-model job): --model ASR_CHECKPOINT --out READBACK --readback-from RUN

The qualification switch changes only the child test server's in-memory capability
advertisement. The shipped served_outputs table is never changed by this check.
No external server, credentials, downloads or production endpoint is used.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import socket
import subprocess
import sys
import time
import unicodedata
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import httpx  # noqa: E402

from yunshu_verify.hermetic import scrub, server_env  # noqa: E402

ZH = [
    "今天的天空很藍，適合出去散步。",
    "請記得帶傘，下午可能會下雨。",
    "早餐有熱豆漿和剛烤好的麵包。",
    "我們明天早上九點在車站見面。",
    "這本書介紹臺灣的山林與河流。",
    "做完工作以後，先休息十分鐘。",
    "窗邊有一隻橘色的貓在睡覺。",
    "這條路往前走，右邊就是圖書館。",
    "請把音量調小一點，謝謝。",
    "週末可以去海邊看看夕陽。",
    "今天的會議改到下午兩點。",
    "天冷的時候，喝杯溫水很舒服。",
    "請先確認地址，再寄出這封信。",
    "小朋友正在公園裡開心地玩耍。",
    "這道湯要再煮五分鐘就好了。",
    "我把鑰匙放在門口的桌子上。",
    "出發以前，記得檢查車票和行李。",
    "這個問題可以分成三個步驟處理。",
    "聽完這段說明，就可以開始練習。",
    "晚安，祝你今晚有個好夢。",
]
EN = [
    "The blue sky makes this a fine day for a walk.",
    "Please bring an umbrella this afternoon.",
    "Breakfast is warm bread and a cup of tea.",
    "We will meet at the station at nine tomorrow.",
    "This book describes the forests and rivers of Taiwan.",
    "Take a short break after finishing your work.",
    "An orange cat is sleeping beside the window.",
    "The library is on the right at the next corner.",
    "Please turn the volume down a little.",
    "We can watch the sunset at the beach this weekend.",
    "Today's meeting has moved to two in the afternoon.",
    "A cup of warm water is welcome on a cold day.",
    "Check the address before sending the letter.",
    "The children are playing happily in the park.",
    "The soup will be ready in five more minutes.",
    "I left the keys on the table beside the door.",
    "Check your ticket and luggage before leaving.",
    "We can solve this problem in three steps.",
    "Start practising after you hear these instructions.",
    "Good night, and I hope you sleep well.",
]


def write_wav(path: Path, pcm: bytes, rate: int = 24000) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)


def stream_reply(client, path, body, *, chat=False):
    start = time.perf_counter()
    out = dict(
        text="",
        first_text_s=None,
        first_audio_s=None,
        first_sound_s=None,
        audio_samples=0,
        audio_arrivals=[],
    )
    sound, rate, ended = bytearray(), 24000, False
    playback_end = 0.0
    with client.stream("POST", path, json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                ended = True
                break
            event, now = json.loads(data), time.perf_counter() - start
            if "error" in event or event.get("type") == "error":
                raise RuntimeError(str(event))
            if chat:
                choices = event.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                text = delta.get("content") or ""
                audio = (delta.get("audio") or {}).get("data")
                if event.get("usage"):
                    out["usage"] = event["usage"]
                if choices and choices[0].get("finish_reason"):
                    out["finish_reason"] = choices[0]["finish_reason"]
            else:
                text = event.get("delta", "") if event.get("type") == "text" else ""
                audio = event.get("delta") if event.get("type") == "audio" else None
                rate = event.get("sr", rate)
                if event.get("type") == "done":
                    out["engine_stats"] = event
            if text:
                if out["first_text_s"] is None:
                    out["first_text_s"] = now
                out["text"] += text
            if audio:
                pcm = base64.b64decode(audio, validate=True)
                if not pcm:
                    continue
                if out["first_audio_s"] is None:
                    out["first_audio_s"] = now
                playback_start = max(now, playback_end)
                if out["first_sound_s"] is None:
                    # Packet arrival plus the first non-silent sample's playback
                    # offset. Threshold: 4 PCM16 units; this is an onset estimate.
                    onset = next(
                        (
                            i
                            for i, value in enumerate(array("h", pcm))
                            if abs(value) > 4
                        ),
                        None,
                    )
                    if onset is not None:
                        out["first_sound_s"] = playback_start + onset / rate
                playback_end = playback_start + len(pcm) / (2 * rate)
                out["audio_arrivals"].append(dict(at_s=now, samples=len(pcm) // 2))
                sound.extend(pcm)
    if not ended:
        raise RuntimeError("speech stream ended without [DONE]")
    out["total_s"] = time.perf_counter() - start
    out["audio_samples"] = len(sound) // 2
    out["sample_rate"] = rate
    out["audio_s"] = out["audio_samples"] / rate
    out["first_audio_after_text_s"] = (
        out["first_audio_s"] - out["first_text_s"]
        if out["first_audio_s"] is not None and out["first_text_s"] is not None
        else None
    )
    out["rtf"] = out["total_s"] / out["audio_s"] if out["audio_s"] else None
    out["first_sound_after_text_s"] = (
        out["first_sound_s"] - out["first_text_s"]
        if out["first_sound_s"] is not None and out["first_text_s"] is not None
        else None
    )
    playback_end, gap = out["first_audio_s"] or 0.0, 0.0
    for piece in out["audio_arrivals"]:
        gap = max(gap, piece["at_s"] - playback_end)
        playback_end = max(playback_end, piece["at_s"]) + piece["samples"] / rate
    out["max_playback_underflow_s"] = gap
    if out.get("usage"):
        elapsed = out["total_s"] - (out["first_text_s"] or 0)
        out["decode_tokens_s"] = max(0, out["usage"]["completion_tokens"] - 1) / max(
            elapsed, 1e-9
        )
    return out, bytes(sound)


def normalized(text: str, language: str) -> list[str]:
    from yunshu_engine.arch.minicpm_o.spoken import simplified

    text = unicodedata.normalize("NFKC", simplified(text)).lower()
    text = "".join(c if c.isalnum() or c.isspace() else " " for c in text)
    return list("".join(text.split())) if language == "zh" else text.split()


def errors(reference: list[str], hypothesis: list[str]) -> int:
    prev = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        row = [i]
        for j, other in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (word != other)))
        prev = row
    return prev[-1]


def plain_chat(client, model):
    return stream_reply(
        client,
        "/v1/chat/completions",
        dict(
            model=model,
            messages=[
                dict(role="user", content="Explain how rain forms in about 120 words.")
            ],
            stream=True,
            stream_options=dict(include_usage=True),
            max_tokens=160,
            temperature=0,
        ),
        chat=True,
    )[0]


def generation(client, model, out):
    rows = []
    baselines = [plain_chat(client, model) for _ in range(2)]
    beside = []
    for language, sentences in (("zh", ZH), ("en", EN)):
        for i, sentence in enumerate(sentences):
            prompt = (
                "請只用繁體中文照寫以下句子，不要補充："
                if language == "zh"
                else "Repeat only this sentence: "
            ) + sentence
            chat = i % 2 == 0
            body = (
                dict(
                    model=model,
                    messages=[dict(role="user", content=prompt)],
                    modalities=["text", "audio"],
                    audio=dict(voice=language, format="pcm16"),
                    max_tokens=96,
                    temperature=0,
                    stream=True,
                )
                if chat
                else dict(
                    text=prompt,
                    speaker=language,
                    thinker_max_new_tokens=96,
                    temperature=0,
                )
            )
            path = "/v1/chat/completions" if chat else "/v1/omni/speech/stream"
            # The last answer of each language shares the same live model with a chat row.
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                other = pool.submit(plain_chat, client, model) if i == 19 else None
                record, pcm = stream_reply(client, path, body, chat=chat)
                if other is not None:
                    beside.append(other.result())
            name = f"{language}-{i + 1:02d}.wav"
            write_wav(out / name, pcm, record["sample_rate"])
            record.update(
                language=language, index=i + 1, path=path, prompt=prompt, wav=name
            )
            rows.append(record)
            print(
                json.dumps(
                    {
                        k: record[k]
                        for k in (
                            "language",
                            "index",
                            "first_sound_after_text_s",
                            "audio_s",
                            "rtf",
                        )
                    }
                ),
                flush=True,
            )
            (out / "generation.json").write_text(
                json.dumps(
                    dict(
                        model=model,
                        cases=rows,
                        baseline_chat=baselines,
                        beside_chat=beside,
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            if not record["text"].strip() or not pcm or record["first_sound_s"] is None:
                raise RuntimeError(f"{name}: missing text or sound")
    # Also exercise Chat's complete WAV response through the same turn.
    response = client.post(
        "/v1/chat/completions",
        json=dict(
            model=model,
            messages=[dict(role="user", content="Say hello in English.")],
            modalities=["text", "audio"],
            audio=dict(voice="en", format="wav"),
            max_tokens=48,
            temperature=0,
        ),
    )
    response.raise_for_status()
    complete = response.json()
    (out / "chat-complete.json").write_text(
        json.dumps(complete, ensure_ascii=False) + "\n"
    )
    message = complete["choices"][0]["message"]
    assert message["audio"]["transcript"] == message["content"]
    (out / "chat-complete.wav").write_bytes(
        base64.b64decode(message["audio"]["data"], validate=True)
    )
    realtime(str(client.base_url).rstrip("/"), model, out)


def realtime(url, model, out):
    from urllib.parse import urlencode

    from websockets.sync.client import connect

    target = (
        url.replace("http://", "ws://") + "/v1/realtime?" + urlencode({"model": model})
    )
    events, sound = [], bytearray()
    with connect(target, proxy=None, open_timeout=30) as ws:
        ws.send(
            json.dumps(
                dict(
                    type="session.update",
                    session=dict(
                        modalities=["text", "audio"],
                        voice="en",
                        turn_detection=None,
                    ),
                )
            )
        )
        ws.send(
            json.dumps(
                dict(
                    type="conversation.item.create",
                    item=dict(
                        type="message",
                        role="user",
                        content=[dict(type="input_text", text="Say hello in English.")],
                    ),
                )
            )
        )
        ws.send(json.dumps(dict(type="response.create")))
        while True:
            event = json.loads(ws.recv(timeout=600))
            if event["type"] == "error":
                raise RuntimeError(str(event))
            if event["type"] == "response.output_audio.delta":
                sound.extend(base64.b64decode(event["delta"], validate=True))
                event = {**event, "delta": "<saved as PCM>"}
            events.append(event)
            if event["type"] == "response.done":
                if event["response"].get("status") != "completed":
                    raise RuntimeError(str(event))
                break
    (out / "realtime.json").write_text(
        json.dumps(events, ensure_ascii=False, indent=2) + "\n"
    )
    if not sound:
        raise RuntimeError("realtime returned no sound")
    write_wav(out / "realtime.wav", bytes(sound))


def readback(client, model, source, out):
    generation = json.loads((source / "generation.json").read_text())
    rows, totals = [], {"zh": [0, 0], "en": [0, 0]}
    for record in generation["cases"]:
        with (source / record["wav"]).open("rb") as audio:
            response = client.post(
                "/v1/audio/transcriptions",
                data=dict(model=model, language=record["language"]),
                files={"file": (record["wav"], audio, "audio/wav")},
            )
        response.raise_for_status()
        heard = response.json()["text"]
        reference = normalized(record["text"], record["language"])
        hypothesis = normalized(heard, record["language"])
        count = errors(reference, hypothesis)
        row = dict(
            **record,
            heard=heard,
            edits=count,
            reference_units=len(reference),
            error_rate=count / max(1, len(reference)),
        )
        rows.append(row)
        print(
            json.dumps({k: row[k] for k in ("language", "index", "error_rate")}),
            flush=True,
        )
        total = totals[record["language"]]
        total[0] += count
        total[1] += len(reference)
        (out / "readback.json").write_text(
            json.dumps(
                dict(
                    asr=model,
                    source=str(source),
                    cases=rows,
                    rates={
                        k: dict(
                            metric="CER" if k == "zh" else "WER",
                            edits=v[0],
                            units=v[1],
                            rate=v[0] / max(1, v[1]),
                        )
                        for k, v in totals.items()
                    },
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )


def serve(args):
    scrub(in_place=True)
    if args.qualify_tts_config:
        from yunshu_engine.arch.formats import senses

        senses._VOICE_SERVED = (*senses._VOICE_SERVED, "tts_config")
    import uvicorn

    from yunshu_gateway.main import app

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--readback-from", type=Path)
    parser.add_argument("--qualify-tts-config", action="store_true")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=18767)
    args = parser.parse_args(argv)
    if args.port == 8000:
        parser.error("production port 8000 is forbidden")
    if args.serve:
        serve(args)
        return 0
    if not Path(args.model).is_dir():
        parser.error("model must be an existing local checkpoint (no downloads)")
    args.out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--serve",
        "--model",
        args.model,
        "--out",
        str(args.out),
        "--port",
        str(port),
    ]
    if args.qualify_tts_config:
        command.append("--qualify-tts-config")
    with (args.out / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=server_env(
                declared={
                    "PYTHONPATH": str(ROOT / "python"),
                    "YUNSHU_MODEL": str(Path(args.model).resolve()),
                    "YUNSHU_AUTH_DISABLED": "true",
                }
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=600, trust_env=False
            ) as client:
                deadline = time.monotonic() + 900
                while True:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(
                            "isolated server did not start; see server.log"
                        )
                    try:
                        response = client.get("/v1/models")
                        response.raise_for_status()
                        model = response.json()["data"][0]["id"]
                        break
                    except (httpx.HTTPError, IndexError):
                        time.sleep(1)
                if args.readback_from:
                    readback(client, model, args.readback_from, args.out)
                else:
                    generation(client, model, args.out)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()  # only the test server this harness started
                proc.wait(timeout=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
