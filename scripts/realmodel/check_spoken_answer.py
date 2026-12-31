"""Isolated HTTP spoken-answer qualification, run by the lead through gpuq.

Generation: --model CHECKPOINT --out RUN [--qualify-tts-config]
Readback (a separate one-model job): --model ASR_CHECKPOINT --out READBACK --readback-from RUN
The rest of what a model that hears and sees is asked over the API, one job a part:
--model CHECKPOINT --out RUN --part hearing --data CLIPS   (CLIPS/{zh,libri}.jsonl of {file, ref, sec})
--model CHECKPOINT --out RUN --part seeing | cache
--model CHECKPOINT --out RUN --part beside --other CHAT_CHECKPOINT
Every part writes PART.json as it goes and exits 1 if a check in it failed.

The qualification switch changes only the child test server's in-memory capability
advertisement. The shipped served_outputs table is never changed by this check.
No external server, credentials, downloads or production endpoint is used.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import subprocess
import sys
import time
import unicodedata
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.append(
    str(ROOT / "scripts" / "research")
)  # s36_asr: the normaliser of every ASR number here

import httpx  # noqa: E402

from yunshu_verify.hermetic import scrub, server_env  # noqa: E402
from yunshu_verify.serverlaunch import free_port  # noqa: E402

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


# ---- what is heard, seen and reused (--part) -------------------------------------------------------------------------

SAY = {
    "en": "Please listen to the audio snippet carefully and transcribe the content.",
    "zh": "请仔细听这段音频片段，并将其内容逐字记录。",
}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def clip(data: bytes) -> dict:
    return {"type": "input_audio", "input_audio": {"data": b64(data), "format": "wav"}}


def picture(data: bytes) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + b64(data)},
    }


def film(data: bytes) -> dict:
    return {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64," + b64(data)},
    }


def words(text: str) -> dict:
    return {"type": "text", "text": text}


def user(*parts: dict) -> dict:
    return {"role": "user", "content": list(parts)}


def drawn(text: str, color: tuple[int, int, int], side: int) -> bytes:
    """A square of one colour with ``text`` written large on it, as PNG."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (side, side), color)
    font = ImageFont.load_default(size=side // 4)
    ImageDraw.Draw(image).text(
        (side // 8, side // 3), text, fill=(255, 255, 255), font=font
    )
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def moving(
    path: Path, colors: list[tuple[int, int, int]], seconds: int = 3, fps: int = 10
) -> bytes:
    """A film that shows each colour (RGB) for ``seconds``, one after the other."""
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (448, 448)
    )
    for r, g, b in colors:
        for _ in range(seconds * fps):
            writer.write(np.full((448, 448, 3), (b, g, r), np.uint8))
    writer.release()
    return path.read_bytes()


def spoken_question(out: Path, name: str, text: str) -> bytes:
    """``text`` recorded by the system voice, 16 kHz mono WAV."""
    aiff, wav = out / f"{name}.aiff", out / f"{name}.wav"
    subprocess.run(
        ["/usr/bin/say", "-v", "Samantha", "-o", str(aiff), text], check=True
    )
    subprocess.run(
        [
            "/usr/bin/afconvert",
            "-f",
            "WAVE",
            "-d",
            "LEI16@16000",
            "-c",
            "1",
            str(aiff),
            str(wav),
        ],
        check=True,
    )
    return wav.read_bytes()


def siren(seconds: float = 4.0, rate: int = 16000) -> bytes:
    """A two-tone emergency siren, as a WAV."""
    import io
    import math

    samples = array(
        "h",
        (
            int(
                12000
                * math.sin(
                    2
                    * math.pi
                    * (600 if int(i / rate * 2) % 2 == 0 else 900)
                    * i
                    / rate
                )
            )
            for i in range(int(seconds * rate))
        ),
    )
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return out.getvalue()


def ask(client, model, messages, **more) -> dict:
    body = dict(
        model=model, messages=messages, temperature=0, max_tokens=200,
        chat_template_kwargs={"enable_thinking": False},
    )  # fmt: skip
    body.update(more)
    start = time.perf_counter()
    response = client.post("/v1/chat/completions", json=body)
    if response.status_code != 200:
        return dict(
            status=response.status_code, error=response.text[:600], text="", cached=0
        )
    got = response.json()
    message = got["choices"][0]["message"]
    usage = got.get("usage") or {}
    return dict(
        status=200,
        text=message.get("content")
        or (message.get("audio") or {}).get("transcript")
        or "",
        sound=(message.get("audio") or {}).get("data"),
        prompt=usage.get("prompt_tokens"),
        cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        tool_calls=message.get("tool_calls"),
        reasoning=(message.get("reasoning_content") or "")[:200] or None,
        seconds=round(time.perf_counter() - start, 3),
    )


class Report:
    """The checks of one part, written after each so that a killed job keeps what it learned."""

    def __init__(self, path: Path):
        self.path, self.rows, self.failed = path, [], []

    def note(self, name: str, ok: bool | None = None, **facts) -> None:
        facts.pop("sound", None)
        row = dict(name=name, ok=ok, **facts)
        self.rows.append(row)
        if ok is False:
            self.failed.append(name)
        print(json.dumps(row, ensure_ascii=False)[:600], flush=True)
        self.path.write_text(
            json.dumps(
                dict(failed=self.failed, checks=self.rows), ensure_ascii=False, indent=1
            )
            + "\n"
        )


def says(answer: dict, *expected: str) -> bool:
    text = answer["text"].lower()
    return answer["status"] == 200 and all(e.lower() in text for e in expected)


def clips_of(data: Path, name: str) -> list[dict]:
    return [
        json.loads(x) for x in (data / f"{name}.jsonl").read_text().splitlines() if x
    ]


def hearing(client, model, out, args, report):
    from s36_asr import score_set

    sets = {"en": clips_of(args.data, "libri"), "zh": clips_of(args.data, "zh")}
    transcribes = True
    for lang, clips in sets.items():
        chat, route = [], []
        for n, item in enumerate(clips):
            data = Path(item["file"]).read_bytes()
            got = ask(client, model, [user(clip(data), words(SAY[lang]))])
            if got["status"] != 200:
                report.note(f"hear-{lang}", False, clip=n, **got)
                return
            chat.append(dict(ref=item["ref"], hyp=got["text"]))
            if transcribes:
                response = client.post(
                    "/v1/audio/transcriptions",
                    data=dict(model=model, language=lang),
                    files={"file": ("clip.wav", data, "audio/wav")},
                )
                if response.status_code != 200:
                    transcribes = False
                    report.note(
                        "transcriptions-route",
                        None,
                        status=response.status_code,
                        said=response.text[:400],
                    )
                else:
                    route.append(dict(ref=item["ref"], hyp=response.json()["text"]))
            if n % 25 == 24 or n + 1 == len(clips):
                report.note(
                    f"hear-{lang}-{n + 1}",
                    None,
                    chat=score_set(chat, lang),
                    transcriptions=score_set(route, lang) if route else None,
                )
        report.note(
            f"hear-{lang}",
            score_set(chat, lang)["rate"] < (0.05 if lang == "en" else 0.12),
            **score_set(chat, lang),
        )

    release_prompts(client, model, report, sets)

    first = spoken_question(
        out, "q1", "My favourite colour is teal. Please remember it, and just say okay."
    )
    second = spoken_question(
        out, "q2", "What is my favourite colour? Answer with the colour."
    )
    voice = dict(modalities=["text", "audio"], audio=dict(voice="en", format="wav"))
    one = ask(client, model, [user(clip(first))], **voice)
    report.note("voice-question", bool(one.get("sound")), **one)
    two = ask(
        client,
        model,
        [
            user(clip(first)),
            {"role": "assistant", "content": one["text"]},
            user(clip(second)),
        ],
        **voice,
    )
    report.note(
        "voice-second-turn", says(two, "teal") and bool(two.get("sound")), **two
    )

    a, b = sets["en"][0], sets["en"][2]
    got = ask(
        client,
        model,
        [
            user(
                clip(Path(a["file"]).read_bytes()),
                clip(Path(b["file"]).read_bytes()),
                words("Transcribe both clips, the first and then the second."),
            )
        ],
    )
    from s36_asr import normalize_en

    both = normalize_en(got["text"]).split()
    ref = normalize_en(a["ref"] + " " + b["ref"]).split()
    report.note(
        "two-clips",
        got["status"] == 200 and len(set(ref) - set(both)) <= len(set(ref)) // 5,
        **got,
    )
    asked = spoken_question(out, "q3", "What colour is the square in the picture?")
    got = ask(
        client, model, [user(picture(drawn("7", (200, 30, 30), 448)), clip(asked))]
    )
    report.note("clip-with-picture", says(got, "red"), **got)


def seeing(client, model, out, args, report):
    for side, number, color, name in (
        (224, "31", (30, 30, 200), "blue"),
        (672, "52", (30, 140, 30), "green"),
        (1344, "87", (200, 30, 30), "red"),
    ):
        got = ask(
            client,
            model,
            [
                user(
                    picture(drawn(number, color, side)),
                    words("Which number is written, and on which colour?"),
                )
            ],
        )
        report.note(f"picture-{side}", says(got, number, name), **got)
    weather = {"type": "function", "function": {"name": "get_weather", "description": "The weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}  # fmt: skip
    got = ask(
        client,
        model,
        [user(words("What is the weather in Taipei right now? Use the tool."))],
        tools=[weather],
    )
    calls = got.get("tool_calls") or []
    report.note(
        "tool-call",
        got["status"] == 200
        and len(calls) == 1
        and calls[0]["function"]["name"] == "get_weather"
        and "taipei" in calls[0]["function"]["arguments"].lower(),
        **got,
    )
    one, two = drawn("14", (30, 30, 200), 448), drawn("68", (30, 140, 30), 448)
    got = ask(
        client,
        model,
        [
            user(
                picture(one),
                picture(two),
                words("Which number is in the first picture and which in the second?"),
            )
        ],
    )
    report.note(
        "two-pictures",
        says(got, "14", "68") and got["text"].find("14") < got["text"].find("68"),
        **got,
    )
    first = ask(client, model, [user(picture(one), words("Which number is this?"))])
    report.note("picture-earlier-turn-1", says(first, "14"), **first)
    got = ask(
        client,
        model,
        [
            user(picture(one), words("Which number is this?")),
            {"role": "assistant", "content": first["text"]},
            user(words("Which colour was behind it?")),
        ],
    )
    report.note("picture-earlier-turn-2", says(got, "blue"), **got)

    film_bytes = moving(
        out / "three.mp4", [(200, 30, 30), (30, 140, 30), (30, 30, 200)], seconds=4
    )
    got = ask(
        client,
        model,
        [
            user(
                film(film_bytes),
                words(
                    "This video shows one plain colour after another. Name the colours in order."
                ),
            )
        ],
    )
    text = got["text"].lower()
    report.note(
        "video-order",
        got["status"] == 200
        and 0 <= text.find("red") < text.find("green") < text.find("blue"),
        **got,
    )
    got = ask(
        client,
        model,
        [
            user(
                film(film_bytes),
                words(
                    "The frames are marked with their time. At about which second does the screen first turn blue? Answer with a number."
                ),
            )
        ],
    )
    report.note("video-times", any(x in got["text"] for x in ("8", "9")), **got)
    log = (out / "server.log").read_text(errors="replace")
    report.note(
        "video-as-frames",
        "video_frames_as_images" in log or "frames" in log,
        frames_in_log="video_frames_as_images" in log,
    )


def release_prompts(client, model, report, sets):
    """The other audio tasks of the release, in the words its own documentation gives them."""
    english = Path(sets["en"][4]["file"]).read_bytes()
    chinese = Path(sets["zh"][4]["file"]).read_bytes()
    got = ask(client, model, [user(clip(english), words(SAY["zh"]))])
    report.note(
        "translate-en-to-zh",
        got["status"] == 200
        and sum("\u4e00" <= c <= "\u9fff" for c in got["text"]) >= 5,
        ref=sets["en"][4]["ref"],
        **got,
    )
    got = ask(client, model, [user(clip(chinese), words(SAY["en"]))])
    report.note(
        "translate-zh-to-en",
        got["status"] == 200
        and len(got["text"].split()) >= 4
        and got["text"].isascii(),
        ref=sets["zh"][4]["ref"],
        **got,
    )
    got = ask(
        client,
        model,
        [user(clip(english), words("Summarize the main content of the audio."))],
    )
    report.note(
        "summarize-audio",
        got["status"] == 200 and len(got["text"]) > 20,
        ref=sets["en"][4]["ref"],
        **got,
    )
    got = ask(
        client,
        model,
        [
            user(
                clip(siren()),
                words(
                    "Utilize one keyword to convey the audio's content or the associated scene."
                ),
            )
        ],
    )
    report.note(
        "name-a-sound",
        says(got, "siren") or says(got, "alarm") or says(got, "emergency"),
        **got,
    )


def same_length_other(data: bytes) -> bytes:
    """A recording of exactly the same length that says something else: the samples backwards."""
    import io

    with wave.open(io.BytesIO(data)) as wav:
        params, frames = wav.getparams(), array("h", wav.readframes(wav.getnframes()))
    frames.reverse()
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams(params)
        wav.writeframes(frames.tobytes())
    return out.getvalue()


def cache(client, model, out, args, report):
    speech = spoken_question(
        out,
        "c1",
        "The meeting is on Thursday at half past three, in room two hundred and seven, with the design team.",
    )
    cases = {
        "audio": (clip(speech), clip(same_length_other(speech)), "What day is the meeting?"),
        "picture": (picture(drawn("42", (30, 30, 200), 896)), picture(drawn("93", (30, 30, 200), 896)), "Which number is written?"),
        "video": (film(moving(out / "a.mp4", [(200, 30, 30), (30, 140, 30)])), film(moving(out / "b.mp4", [(30, 30, 200), (30, 140, 30)])), "Which colour comes first?"),
    }  # fmt: skip
    for name, (media, other, question) in cases.items():
        opening = user(media, words(question))
        first = ask(client, model, [opening])
        history = [
            opening,
            {"role": "assistant", "content": first["text"]},
            user(words("Say that again in a full sentence.")),
        ]
        # cold: a salt of its own takes nothing from the turns before it
        cold = ask(client, model, history, cache_salt=f"cold-{name}-{time.time_ns()}")
        warm = ask(client, model, history)
        report.note(
            f"{name}-turn2",
            warm["status"] == 200
            and warm["cached"] > 0
            and warm["text"] == cold["text"],
            warm=warm,
            cold=cold,
        )
        changed = [user(other, words(question)), *history[1:]]
        miss = ask(client, model, changed)
        report.note(
            f"{name}-other-of-the-same-length",
            miss["status"] == 200 and miss["cached"] < warm["cached"],
            cached=miss["cached"],
            hit=warm["cached"],
            text=miss["text"],
        )


def beside(client, model, out, args, report):
    other = args.other.name

    def chat():
        return stream_reply(client, "/v1/chat/completions", dict(
            model=other, stream=True, stream_options=dict(include_usage=True), max_tokens=400, temperature=0, ignore_eos=True,
            chat_template_kwargs={"enable_thinking": False},
            messages=[dict(role="user", content="Explain how rain forms, at length.")],
        ), chat=True)[0]  # fmt: skip

    def speak(sentence):
        return stream_reply(client, "/v1/chat/completions", dict(
            model=model, stream=True, max_tokens=200, temperature=0, modalities=["text", "audio"], audio=dict(voice="en", format="pcm16"),
            messages=[dict(role="user", content=f"Repeat only this: {sentence}")],
        ), chat=True)[0]  # fmt: skip

    long = " ".join(EN[:6])
    keep = (
        "first_sound_s",
        "audio_s",
        "total_s",
        "rtf",
        "max_playback_underflow_s",
        "decode_tokens_s",
    )

    def facts(row):
        return {k: row.get(k) for k in keep}

    speak("Hello.")
    chat()
    alone_chat, alone_speech = chat(), speak(long)
    report.note("chat-alone", None, **facts(alone_chat))
    report.note("speech-alone", alone_speech["audio_s"] > 1, **facts(alone_speech))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(chat), pool.submit(speak, long)
        report.note("chat-beside-speech", None, **facts(a.result()))
        report.note(
            "speech-beside-chat", b.result()["audio_s"] > 1, **facts(b.result())
        )
        both = [pool.submit(speak, long), pool.submit(speak, " ".join(EN[6:12]))]
        for n, f in enumerate(both):
            report.note(
                f"two-spoken-{n + 1}", f.result()["audio_s"] > 1, **facts(f.result())
            )


def page(
    lines: list[str],
    size: tuple[int, int] = (1600, 900),
    font: str = "/System/Library/Fonts/PingFang.ttc",
) -> bytes:
    """A white page with ``lines`` of text, as PNG."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", size, (255, 255, 255))
    face = (
        ImageFont.truetype(font, size[1] // 18)
        if Path(font).exists()
        else ImageFont.load_default(size=size[1] // 18)
    )
    pen = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        pen.text(
            (size[0] // 20, size[1] // 12 + i * size[1] // 9),
            line,
            fill=(0, 0, 0),
            font=face,
        )
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def joined(clips: list[bytes]) -> bytes:
    """Recordings of one format, one after the other."""
    import io

    frames, params = [], None
    for data in clips:
        with wave.open(io.BytesIO(data)) as wav:
            params = params or wav.getparams()
            frames.append(wav.readframes(wav.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams(params)
        wav.writeframes(b"".join(frames))
    return out.getvalue()


def release(client, model, out, args, report):
    """Every task and option of the release's own transformers guide that the other parts do not ask."""
    from s36_asr import normalize_en

    en = clips_of(args.data, "libri")
    voice = dict(modalities=["text", "audio"], audio=dict(voice="en", format="wav"))
    speech = Path(en[1]["file"]).read_bytes()

    persona = {
        "role": "system",
        "content": "You are Captain Finch, a ship's cook. Always introduce yourself by name.",
    }
    got = ask(client, model, [persona, user(words("Who are you?"))], **voice)
    report.note("persona-spoken", says(got, "finch") and bool(got.get("sound")), **got)
    cloning = {
        "role": "system",
        "content": [
            words("Clone the voice in the provided audio prompt."),
            clip(speech),
        ],
    }
    got = ask(client, model, [cloning, user(words("Say good morning."))], **voice)
    report.note("client-voice-sample-accepted", None, **got)
    got = ask(
        client,
        model,
        [user(words("请朗读以下内容。 你好，欢迎来到今天的节目，我们很高兴见到你。"))],
        modalities=["text", "audio"],
        audio=dict(voice="zh", format="wav"),
    )
    report.note("read-aloud-zh", says(got, "欢迎") and bool(got.get("sound")), **got)
    got = ask(
        client,
        model,
        [
            user(
                words(
                    "Please repeat the following speech in the appropriate language."
                ),
                clip(speech),
            )
        ],
        **voice,
    )
    heard, ref = (
        set(normalize_en(got["text"]).split()),
        set(normalize_en(en[1]["ref"]).split()),
    )
    report.note(
        "mimick",
        len(ref - heard) <= len(ref) // 4 and bool(got.get("sound")),
        ref=en[1]["ref"],
        **got,
    )
    got = ask(
        client,
        model,
        [
            user(
                clip(speech),
                words(
                    "Based on the speaker's content, speculate on their gender, condition, age range, and health status."
                ),
            )
        ],
    )
    report.note(
        "speaker-analysis", got["status"] == 200 and len(got["text"]) > 30, **got
    )
    long_clips = [Path(c["file"]).read_bytes() for c in en[10:22]]
    got = ask(
        client,
        model,
        [user(clip(joined(long_clips)), words(SAY["en"]))],
        max_tokens=800,
    )
    wanted = normalize_en(" ".join(c["ref"] for c in en[10:22])).split()
    have = set(normalize_en(got["text"]).split())
    report.note(
        "long-audio",
        sum(w in have for w in wanted) >= 0.85 * len(wanted),
        seconds_of_audio=sum(c["sec"] for c in en[10:22]),
        words=len(wanted),
        **got,
    )

    one, two = drawn("2023", (30, 30, 200), 448), drawn("2007", (30, 140, 30), 448)
    question = words("production year")
    got = ask(
        client,
        model,
        [
            user(picture(one), question),
            {"role": "assistant", "content": "2023"},
            user(picture(two), question),
            {"role": "assistant", "content": "2007"},
            user(picture(drawn("1999", (200, 30, 30), 448)), question),
        ],
    )
    report.note("few-shot-pictures", got["text"].strip().strip(".") == "1999", **got)
    many = [
        picture(drawn(n, c, 448))
        for n, c in (
            ("11", (30, 30, 200)),
            ("22", (30, 140, 30)),
            ("33", (200, 30, 30)),
            ("44", (90, 90, 90)),
            ("55", (120, 60, 160)),
        )
    ]
    got = ask(
        client,
        model,
        [user(*many, words("List the numbers of the five pictures in order."))],
    )
    report.note(
        "five-pictures",
        all(n in got["text"] for n in ("11", "22", "33", "44", "55")),
        **got,
    )
    lines = [
        "Invoice 4821 - Harbour Supplies Ltd.",
        "Total due: 1,306.50 EUR",
        "臺灣的山林與河流 第三章",
        "Pay before 14 March.",
    ]
    got = ask(
        client,
        model,
        [
            user(
                picture(page(lines)),
                words("Read all the text in the picture, line by line."),
            )
        ],
    )
    report.note(
        "ocr-page",
        all(x in got["text"] for x in ("4821", "1,306.50", "14 March", "臺灣")),
        **got,
    )
    got = ask(
        client,
        model,
        [
            user(
                picture(page(["Serial number: QX-77341"], size=(4096, 4096))),
                words("What is the serial number?"),
            )
        ],
    )
    report.note("picture-4096", says(got, "77341"), **got)
    colors = [(200, 30, 30), (30, 140, 30), (30, 30, 200), (200, 200, 30)]
    long_film = moving(out / "long.mp4", colors * 3, seconds=10, fps=4)
    got = ask(
        client,
        model,
        [
            user(
                film(long_film),
                words(
                    "This video shows plain colours one after another. How many times does the screen turn red? Answer with a number."
                ),
            )
        ],
    )
    report.note("video-two-minutes", "3" in got["text"], **got)
    extra = {
        "type": "video_url",
        "video_url": {
            "url": "data:video/mp4;base64," + b64(long_film),
            "stack_frames": 5,
            "use_audio": True,
        },
    }
    got = ask(client, model, [user(extra, words("Name the first colour."))])
    report.note("video-options-accepted", None, **got)
    # translation, asked two ways: the release's prompt before the recording (its own example's order), and in words
    chinese = Path(clips_of(args.data, "zh")[4]["file"]).read_bytes()
    foreign = Path(en[4]["file"]).read_bytes()
    into_zh = words("Translate what is said into Chinese. Answer in Chinese only.")
    into_en = words("Translate what is said into English. Answer in English only.")
    for name, parts in (
        ("translate-en-zh-release-order", [words(SAY["zh"]), clip(foreign)]),
        ("translate-en-zh-in-words", [clip(foreign), into_zh]),
        ("translate-zh-en-release-order", [words(SAY["en"]), clip(chinese)]),
        ("translate-zh-en-in-words", [clip(chinese), into_en]),
    ):
        got = ask(client, model, [user(*parts)])
        han = sum("\u4e00" <= c <= "\u9fff" for c in got["text"])
        ok = (
            han >= 10
            if "-en-zh" in name
            else han == 0 and len(got["text"].split()) >= 6
        )
        report.note(name, got["status"] == 200 and ok, **got)
    got = ask(
        client,
        model,
        [
            user(
                {
                    "type": "audio_url",
                    "audio_url": {"url": "data:audio/wav;base64," + b64(speech)},
                },
                words(SAY["en"]),
            )
        ],
    )
    report.note("audio-url-part", got["status"] == 200 and len(got["text"]) > 10, **got)

    got = ask(
        client,
        model,
        [user(words("Which is larger, 9.11 or 9.9?"))],
        chat_template_kwargs={"enable_thinking": True},
        max_tokens=800,
    )
    report.note("thinking", says(got, "9.9") and bool(got.get("reasoning")), **got)
    weather = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    first = ask(
        client, model, [user(words("What is the weather in Beijing?"))], tools=[weather]
    )
    calls = first.get("tool_calls") or []
    if calls:
        got = ask(
            client,
            model,
            [
                user(words("What is the weather in Beijing?")),
                {"role": "assistant", "content": None, "tool_calls": calls},
                {
                    "role": "tool",
                    "tool_call_id": calls[0]["id"],
                    "content": "Sunny, 25C",
                },
            ],
            tools=[weather],
        )
        report.note("tool-result-turn", says(got, "25"), **got)
    else:
        report.note("tool-result-turn", False, **first)
    streamed, _ = stream_reply(
        client,
        "/v1/chat/completions",
        dict(
            model=model,
            stream=True,
            max_tokens=80,
            temperature=0,
            messages=[{"role": "user", "content": "Write a short poem."}],
        ),
        chat=True,
    )
    report.note(
        "streamed-text",
        len(streamed["text"]) > 20,
        first_text_s=streamed["first_text_s"],
    )
    response = client.post(
        "/v1/audio/speech",
        json=dict(model=model, input="Hello there.", voice="en", response_format="wav"),
    )
    report.note(
        "audio-speech-route",
        None,
        status=response.status_code,
        said=response.text[:300] if response.status_code != 200 else "audio",
        bytes=len(response.content),
    )


PARTS = {
    "hearing": hearing,
    "seeing": seeing,
    "cache": cache,
    "beside": beside,
    "release": release,
}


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
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument(
        "--data", type=Path, help="hearing: the clips and their transcripts"
    )
    parser.add_argument(
        "--other", type=Path, help="beside: the chat model that runs next to the voice"
    )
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
    if args.part in ("hearing", "release") and not args.data:
        parser.error(f"--part {args.part} needs --data")
    if args.part == "beside" and not (args.other and args.other.is_dir()):
        parser.error("--part beside needs --other, a local chat checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    port = free_port()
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
    served = {"YUNSHU_MODEL": str(Path(args.model).resolve())}
    if args.part == "beside":
        models = args.out / "models"
        models.mkdir(exist_ok=True)
        for path in (Path(args.model), args.other):
            link = models / path.name
            if not link.is_symlink():
                link.symlink_to(path.resolve())
        served = {"YUNSHU_MULTI_MODEL": "1", "YUNSHU_MODELS_DIR": str(models)}
    with (args.out / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=server_env(
                declared={
                    "PYTHONPATH": str(ROOT / "python"),
                    **served,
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
                        listed = [m["id"] for m in response.json()["data"]]
                        model = next(
                            i for i in (Path(args.model).name, *listed) if i in listed
                        )
                        break
                    except (httpx.HTTPError, IndexError):
                        time.sleep(1)
                if args.part:
                    report = Report(args.out / f"{args.part}.json")
                    PARTS[args.part](client, model, args.out, args, report)
                    if report.failed:
                        print("FAILED:", ", ".join(report.failed), flush=True)
                        return 1
                elif args.readback_from:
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
