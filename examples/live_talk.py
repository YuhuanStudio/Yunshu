"""live_talk.py: talk with a full-duplex model through the OpenAI Realtime API, with OpenAI's own client library.

The model listens while it speaks, decides itself when to answer, and can be interrupted by talking over it. It needs a
full-duplex checkpoint (MiniCPM-o 5.5); see docs/guides/REALTIME_DUPLEX.md.

    uv run yunshu serve -m /path/to/MiniCPM-o-5_5-4bit --port 8000
    uv run --with openai --with numpy --with sounddevice python examples/live_talk.py            # microphone, headphones
    uv run --with openai --with numpy python examples/live_talk.py --wav question.wav --out reply.wav

A tool (``clock``) is offered, so "what time is it?" shows a call and its result. ``--image`` shows the model one
picture every second, as a camera or a shared screen would.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime
import json
import mimetypes
import wave
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

RATE = 24000  # the Realtime API's PCM16
PIECE = RATE // 10  # 100 ms

CLOCK = {
    "type": "function",
    "name": "clock",
    "description": "The current local time",
    "parameters": {"type": "object", "properties": {}},
}


def read_wav(path: Path) -> np.ndarray:
    """Any mono or stereo PCM16 WAV as 24 kHz mono samples."""
    with wave.open(str(path), "rb") as f:
        rate, channels = f.getframerate(), f.getnchannels()
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    pcm = pcm.reshape(-1, channels).mean(axis=1)
    at = np.arange(int(pcm.size * RATE / rate)) * rate / RATE
    return np.interp(at, np.arange(pcm.size), pcm).astype("<i2")


async def microphone():
    """100 ms pieces of the default input device."""
    import sounddevice as sd

    loop, pieces = asyncio.get_running_loop(), asyncio.Queue()

    def heard(data, frames, time, status):
        loop.call_soon_threadsafe(pieces.put_nowait, data[:, 0].copy())

    with sd.InputStream(RATE, PIECE, channels=1, dtype="int16", callback=heard):
        while True:
            yield await pieces.get()


async def recording(pcm: np.ndarray, silence_after: float):
    """A WAV as a microphone would give it: in real time, then silence while the answer comes."""
    total = np.concatenate([pcm, np.zeros(int(silence_after * RATE), "<i2")])
    loop = asyncio.get_running_loop()
    start = loop.time()
    for at in range(0, total.size, PIECE):
        await asyncio.sleep(max(0.0, start + at / RATE - loop.time()))
        yield total[at : at + PIECE]


async def send(connection, sound, picture: str | None):
    sent = 0
    async for piece in sound:
        if picture and sent % RATE < PIECE:  # one picture for each second of sound
            await connection.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": picture}],
                }
            )
        await connection.input_audio_buffer.append(
            audio=base64.b64encode(piece.tobytes()).decode()
        )
        sent += piece.size


async def receive(connection, speaker, reply: bytearray):
    async for event in connection:
        kind = event.type
        if kind == "response.output_audio.delta":
            sound = base64.b64decode(event.delta)
            reply.extend(sound)
            if speaker:
                speaker.write(np.frombuffer(sound, dtype="<i2"))
        elif kind == "response.output_audio_transcript.delta":
            print(event.delta, end="", flush=True)
        elif kind == "response.function_call_arguments.done":
            now = datetime.datetime.now().strftime("%H:%M")
            print(f"\n[tool {event.name} -> {now}]", flush=True)
            await connection.conversation.item.create(
                item={
                    "type": "function_call_output",
                    "call_id": event.call_id,
                    "output": json.dumps({"time": now}),
                }
            )
        elif kind == "response.done":
            print(f"\n[{event.response.status}]", flush=True)
        elif kind == "error":
            print(f"\n[error] {event.error.message}", flush=True)


async def talk(args) -> None:
    client = AsyncOpenAI(base_url=f"{args.url}/v1", api_key=args.api_key)
    model = args.model or (await client.models.list()).data[0].id
    picture = None
    if args.image:
        kind = mimetypes.guess_type(args.image)[0] or "image/jpeg"
        data = base64.b64encode(Path(args.image).read_bytes()).decode()
        picture = f"data:{kind};base64,{data}"
    speaker = None
    if not args.wav:
        import sounddevice as sd

        speaker = sd.OutputStream(RATE, channels=1, dtype="int16")
        speaker.start()
    reply = bytearray()
    async with client.realtime.connect(model=model) as connection:
        # what an ordinary Realtime client sends; the model decides the turns itself
        await connection.session.update(
            session={
                "type": "realtime",
                "instructions": args.instructions,
                "output_modalities": ["audio"],
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": RATE},
                        "turn_detection": {"type": "semantic_vad"},
                        "transcription": {"model": "whisper-1"},
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": RATE},
                        "voice": args.voice,
                    },
                },
                "tools": [CLOCK],
                "tool_choice": "auto",
            }
        )
        sound = (
            recording(read_wav(Path(args.wav)), args.listen)
            if args.wav
            else microphone()
        )
        hearing = asyncio.create_task(receive(connection, speaker, reply))
        try:
            await send(connection, sound, picture)
            await asyncio.sleep(1)
        finally:
            hearing.cancel()
    if args.out:
        with wave.open(args.out, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(bytes(reply))
        print(f"\nreply saved to {args.out} ({len(reply) / 2 / RATE:.1f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--model", help="default: the model the server lists first")
    parser.add_argument(
        "--voice", default="alloy", help="alloy, or a local voice: zh, en"
    )
    parser.add_argument(
        "--instructions", default="Answer briefly, in the language you are spoken to."
    )
    parser.add_argument("--wav", help="speak this recording instead of the microphone")
    parser.add_argument(
        "--listen", type=float, default=15, help="seconds of silence after --wav"
    )
    parser.add_argument("--image", help="a picture the model sees every second")
    parser.add_argument("--out", help="save the spoken reply here")
    asyncio.run(talk(parser.parse_args()))


if __name__ == "__main__":
    main()
