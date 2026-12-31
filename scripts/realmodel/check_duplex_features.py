"""What a live talk can do, asked one thing at a time through /v1/realtime of an isolated server: a tool called by
voice, a camera and a screen picture each second, a silent action on something seen, the listen or speak control and
the English voice.

    check_duplex_features.py --model CHECKPOINT --out RUN

The questions are spoken by macOS ``say`` (no model involved) and the pictures are drawn here, so nothing outside this
checkout is needed. Every case writes its sound and its wire events; ``features.json`` says what was heard and done.
Run through gpuq. Never connects to an external server.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from urllib.parse import urlencode

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from scripts.realmodel.check_duplex import at_24k, isolated_server  # noqa: E402

SECOND = 32000  # bytes of one second of 16 kHz PCM16
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def spoken(text: str, voice: str, out: Path) -> bytes:
    """``text`` as 16 kHz mono PCM16, padded to whole seconds."""
    aiff, wav = out.with_suffix(".aiff"), out.with_suffix(".wav")
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav],
        check=True,
    )
    with wave.open(str(wav), "rb") as f:
        pcm = f.readframes(f.getnframes())
    return pcm.ljust((len(pcm) + SECOND - 1) // SECOND * SECOND, b"\0")


def picture(color: str = "white", shape: str | None = None, text: str = "") -> str:
    image = Image.new("RGB", (640, 480), "white" if shape else color)
    draw = ImageDraw.Draw(image)
    if shape == "circle":
        draw.ellipse((170, 90, 470, 390), fill=color)
    if text:
        draw.multiline_text(
            (40, 160), text, fill="black", font=ImageFont.truetype(FONT, 48), spacing=24
        )
    raw = io.BytesIO()
    image.save(raw, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(raw.getvalue()).decode()


async def case(
    url,
    model,
    out,
    name,
    *,
    seconds,
    session,
    tool_results=None,
    tool_delay=0,
    sends=None,
):
    """``seconds``: one (sound or None, picture or None) a second; ``tool_delay``: seconds a tool takes to answer.
    ``sends``: {second: event} a client event sent beside that second's sound. Returns what came back."""
    from websockets.asyncio.client import connect

    target = (
        url.replace("http://", "ws://") + "/v1/realtime?" + urlencode({"model": model})
    )
    heard, text, calls, steps, responses, errors = bytearray(), [], [], [], [], []
    ready, updated = asyncio.Event(), asyncio.Event()
    later: list = []
    clock = dict(start=0.0, first_sound={})

    with (out / f"{name}.jsonl").open("w") as trace:
        async with connect(target, proxy=None, open_timeout=60, max_size=2 << 20) as ws:

            async def read():
                async for raw in ws:
                    event = json.loads(raw)
                    kind, at = event["type"], time.monotonic() - clock["start"]
                    if kind in ("response.audio.delta", "response.output_audio.delta"):
                        pcm = base64.b64decode(event["delta"])
                        heard.extend(pcm)
                        clock["first_sound"].setdefault(len(responses), at)
                        event = {**event, "delta": len(pcm)}
                    elif kind.endswith("audio_transcript.delta"):
                        text.append(event["delta"])
                    elif kind == "response.done":
                        responses.append(event["response"]["status"])
                    elif kind == "response.function_call_arguments.done":
                        calls.append(
                            dict(
                                at_s=at,
                                name=event["name"],
                                arguments=event["arguments"],
                            )
                        )
                        result = (tool_results or {}).get(event["name"], "完成")
                        item = dict(
                            type="function_call_output",
                            call_id=event["call_id"],
                            output=result,
                        )
                        later.append(asyncio.create_task(answer(ws, item, tool_delay)))
                    elif kind == "x_yunshu.duplex.step":
                        steps.append(event)
                    elif kind == "x_yunshu.duplex.ready":
                        ready.set()
                    elif kind == "session.updated":
                        updated.set()
                    elif kind == "error":
                        errors.append(event["error"])
                    trace.write(
                        json.dumps(dict(at_s=at, event=event), ensure_ascii=False)
                        + "\n"
                    )

            reader = asyncio.create_task(read())
            try:
                config = dict(
                    turn_detection=None, input_audio_transcription=None, **session
                )
                await ws.send(json.dumps(dict(type="session.update", session=config)))
                await asyncio.wait_for(updated.wait(), 60)
                await ws.send(json.dumps(dict(type="response.create")))
                await asyncio.wait_for(ready.wait(), 600)
                clock["start"] = time.monotonic()
                for index, (sound, shown) in enumerate(seconds):
                    await asyncio.sleep(
                        max(0, clock["start"] + index + 1 - time.monotonic())
                    )
                    if extra := (sends or {}).get(index):
                        await ws.send(json.dumps(extra))
                    if shown is not None:
                        content = [dict(type="input_image", image_url=shown)]
                        item = dict(type="message", role="user", content=content)
                        await ws.send(
                            json.dumps(dict(type="conversation.item.create", item=item))
                        )
                    await ws.send(
                        json.dumps(
                            dict(
                                type="input_audio_buffer.append",
                                audio=base64.b64encode(
                                    at_24k(sound or bytes(SECOND))
                                ).decode(),
                            )
                        )
                    )
                async with asyncio.timeout(120):
                    while len(steps) < len(seconds) and not reader.done():
                        await asyncio.sleep(0.1)
                await asyncio.sleep(1)
            finally:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader
    with wave.open(str(out / f"{name}.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(24000)
        f.writeframes(heard)
    return dict(
        name=name,
        text="".join(text),
        audio_s=len(heard) / 48000,
        tool_calls=calls,
        responses=responses,
        errors=errors,
        first_sound_s=clock["first_sound"],
        speak_probability=[round(s.get("speak_probability", -1), 3) for s in steps],
        step_ms_max=max((s["elapsed_ms"] for s in steps), default=None),
        # no chat runs beside these cases: what a spoken second costs by itself
        spoken_step_ms=sorted(round(s["elapsed_ms"]) for s in steps if s["speaking"]),
    )


async def answer(ws, item, delay):
    """A tool that takes ``delay`` seconds, while the talk goes on."""
    await asyncio.sleep(delay)
    await ws.send(json.dumps(dict(type="conversation.item.create", item=item)))


def tool(name, description, **properties):
    return dict(
        type="function",
        name=name,
        description=description,
        parameters=dict(
            type="object",
            properties={
                k: dict(type="string", description=v) for k, v in properties.items()
            },
            required=list(properties),
        ),
    )


def timeline(total, sounds=(), pictures=()):
    """``sounds``: (start second, pcm); ``pictures``: (start second, data URL), shown each second from there on."""
    seconds = [[None, None] for _ in range(total)]
    for start, pcm in sounds:
        for k in range(len(pcm) // SECOND):
            seconds[start + k][0] = pcm[k * SECOND : (k + 1) * SECOND]
    for start, url in pictures:
        for k in range(start, total):
            seconds[k][1] = url
    return [tuple(s) for s in seconds]


async def openai_client(url, out: Path):
    """OpenAI's own client library, as the example in ``examples/`` uses it: 24 kHz, ordinary session settings."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(ROOT / "examples" / "live_talk.py"),
        "--url",
        url,
        "--wav",
        str(out / "ask-clock.wav"),
        "--voice",
        "zh",
        "--listen",
        "14",
        "--out",
        str(out / "openai-client.wav"),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        said, _ = await asyncio.wait_for(process.communicate(), 120)
    except TimeoutError:
        process.kill()
        return dict(name="openai_client", failed="no end after 120 s")
    return dict(
        name="openai_client",
        exit=process.returncode,
        output=said.decode(errors="replace")[-1500:],
    )


async def features(url, model, out: Path):
    zh = "Meijia"
    ask = {
        "clock": spoken("請幫我查一下現在幾點了。", zh, out / "ask-clock"),
        "shape": spoken("你現在看到什麼顏色的圖形？", zh, out / "ask-shape"),
        "screen": spoken("畫面上寫了什麼？請念給我聽。", zh, out / "ask-screen"),
        "hello": spoken("你好，請簡單介紹一下你自己。", zh, out / "ask-hello"),
        "english": spoken(
            "What is the capital of France? Answer in one sentence.",
            "Samantha",
            out / "ask-english",
        ),
    }
    brief = dict(voice="zh", instructions="請用繁體中文簡短回答，聽到問題後再回答。")
    cases = {
        "tool": dict(
            seconds=timeline(16, sounds=[(1, ask["clock"])]),
            session=dict(**brief, tools=[tool("clock", "取得現在時間")]),
            tool_results={"clock": "現在是下午三點二十五分。"},
        ),
        "slow_tool": dict(  # the tool takes 20 s; a second question is asked while it runs
            seconds=timeline(40, sounds=[(1, ask["clock"]), (10, ask["hello"])]),
            session=dict(**brief, tools=[tool("clock", "取得現在時間")]),
            tool_results={"clock": "現在是下午三點二十五分。"},
            tool_delay=20,
        ),
        "failing_tool": dict(
            seconds=timeline(18, sounds=[(1, ask["clock"])]),
            session=dict(**brief, tools=[tool("clock", "取得現在時間")]),
            tool_results={"clock": "錯誤：時間服務目前無法使用。"},
        ),
        "typed": dict(  # no sound, only typed words
            seconds=timeline(14),
            session=brief,
            sends={
                2: dict(
                    type="conversation.item.create",
                    item=dict(
                        type="message",
                        role="user",
                        content=[dict(type="input_text", text="七加八等於多少？")],
                    ),
                )
            },
        ),
        "app_event": dict(
            seconds=timeline(16),
            session=dict(
                voice="zh",
                instructions="收到計時器事件時，立刻用繁體中文提醒使用者。其他時候保持安靜。",
                tools=[tool("clock", "取得現在時間")],
            ),
            sends={
                4: dict(
                    type="x_yunshu.duplex.app_event",
                    kind="timer",
                    text="十分鐘計時器時間到了：泡麵好了。",
                )
            },
        ),
        "app_event_no_tools": dict(
            seconds=timeline(16),
            session=dict(
                voice="zh",
                instructions="收到計時器事件時，立刻用繁體中文提醒使用者。其他時候保持安靜。",
            ),
            sends={
                4: dict(
                    type="x_yunshu.duplex.app_event",
                    kind="timer",
                    text="十分鐘計時器時間到了：泡麵好了。",
                )
            },
        ),
        "camera": dict(
            seconds=timeline(
                14,
                sounds=[(3, ask["shape"])],
                pictures=[(0, picture("red", "circle"))],
            ),
            session=brief,
        ),
        "screen": dict(
            seconds=timeline(
                16,
                sounds=[(3, ask["screen"])],
                pictures=[(0, picture(text="會議室 B\n下午三點開會\n帶筆電"))],
            ),
            session=brief,
        ),
        "silent_action": dict(
            seconds=timeline(
                16,
                pictures=[
                    (0, picture("blue", "circle")),
                    (6, picture("red", "circle")),
                ],
            ),
            session=dict(
                voice="zh",
                instructions="看著鏡頭。一看到紅色的圓形，就呼叫 notify 工具，不要說話。",
                tools=[tool("notify", "發出通知", message="通知內容")],
            ),
        ),
        "listen_only": dict(
            seconds=timeline(12, sounds=[(1, ask["hello"])]),
            session=dict(**brief, x_yunshu_speak_threshold=1.0),
        ),
        "eager": dict(
            seconds=timeline(12, sounds=[(1, ask["hello"])]),
            session=dict(**brief, x_yunshu_speak_threshold=0.3),
        ),
        "english": dict(
            seconds=timeline(14, sounds=[(1, ask["english"])]),
            session=dict(
                voice="en",
                instructions="Answer briefly in English once you hear a question.",
            ),
        ),
    }
    results = []
    for name, spec in cases.items():
        try:
            results.append(await case(url, model, out, name, **spec))
        except Exception as exc:  # one case that fails must not hide the others
            results.append(dict(name=name, failed=f"{type(exc).__name__}: {exc}"))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        (out / "features.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n"
        )
    results.append(await openai_client(url, out))
    print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    (out / "features.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if not args.model.is_dir():
        parser.error("model must be a local checkpoint (no downloads)")
    args.out.mkdir(parents=True, exist_ok=True)
    with isolated_server(args) as (client, model):
        asyncio.run(features(str(client.base_url).rstrip("/"), model, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
