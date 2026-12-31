"""SPEC-210 lead qualification on an isolated server, one local model per job.

Generation: --model CHECKPOINT --input-wav RECORDED_ZH.wav --question-end-ms N --out RUN
Readback: --model ASR_CHECKPOINT --readback-from RUN --out READBACK
Run through gpuq --priority -3 --quiet. Never connects to an external server.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import socket
import subprocess
import sys
import time
import wave
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlencode

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(1, str(ROOT))  # the readback helper is one of the scripts

from yunshu_verify.hermetic import scrub, server_env  # noqa: E402


def recording(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("input recording must be mono PCM16 WAV at 16000 Hz")
        return wav.readframes(wav.getnframes())


def at_24k(chunk: bytes) -> bytes:
    """A second of the 16 kHz recording as an OpenAI Realtime client sends it: PCM16 at 24 kHz."""
    pcm = np.frombuffer(chunk, dtype="<i2").astype(np.float32)
    at = np.arange(pcm.size * 3 // 2) * (2 / 3)
    return np.interp(at, np.arange(pcm.size), pcm).astype("<i2").tobytes()


def percentiles(values):
    return (
        dict(
            zip(
                ("p50", "p95", "max"),
                map(float, np.percentile(values, [50, 95, 100])),
                strict=True,
            )
        )
        if values
        else None
    )


class Capture:
    """Arrival times and simulated playback onset, with no audio hardware claim."""

    def __init__(self, question_end_s):
        self.question_end_s = question_end_s
        self.pcm = bytearray()
        self.text = ""
        self.steps = []
        self.onsets = []
        self.playback_end = 0.0

    def take(self, event, at):
        kind = event["type"]
        if kind in {"response.audio.delta", "response.output_audio.delta"}:
            pcm = base64.b64decode(event["delta"], validate=True)
            samples = np.frombuffer(pcm, dtype="<i2")
            start = max(at, self.playback_end)
            self.playback_end = start + len(samples) / 24000
            nonzero = np.flatnonzero(np.abs(samples.astype(np.int32)) > 4)
            if len(nonzero):
                self.onsets.append(start + int(nonzero[0]) / 24000)
            self.pcm.extend(pcm)
            return {**event, "delta": f"<{len(samples)} samples saved to WAV>"}
        if kind in {
            "response.audio_transcript.delta",
            "response.output_audio_transcript.delta",
        }:
            self.text += event["delta"]
        if kind == "x_yunshu.duplex.step":
            self.steps.append({**event, "at_s": at})
        return event

    def summary(self):
        return dict(
            text=self.text,
            language="zh",
            sample_rate=24000,
            audio_s=len(self.pcm) / 48000,
            completed_seconds=len(self.steps),
            first_sound_after_question_s=(self.onsets[0] - self.question_end_s)
            if self.onsets
            else None,
            onset_method="estimated FIFO playback, PCM magnitude > 4; no hardware playback",
            step_rtf=percentiles([s["elapsed_ms"] / 1000 for s in self.steps]),
            completion_lag_s=percentiles([s["at_s"] - s["index"] for s in self.steps]),
            owned_tensor_bytes=percentiles(
                [s["owned_tensor_bytes"] for s in self.steps]
            ),
        )


async def live(url, model, pcm, seconds, out, name, question_end_ms, voice):
    from websockets.asyncio.client import connect

    capture = Capture(question_end_ms / 1000)
    ready, progress = asyncio.Event(), asyncio.Event()
    started = time.monotonic()
    target = (
        url.replace("http://", "ws://") + "/v1/realtime?" + urlencode({"model": model})
    )
    with (out / f"{name}.jsonl").open("w") as trace:
        async with connect(target, proxy=None, open_timeout=60, max_size=2 << 20) as ws:

            async def read():
                async for raw in ws:
                    event = json.loads(raw)
                    if event["type"] == "error":
                        raise RuntimeError(str(event))
                    event = capture.take(event, time.monotonic() - started)
                    trace.write(
                        json.dumps(
                            dict(at_s=time.monotonic() - started, event=event),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    trace.flush()
                    if event["type"] == "session.created":
                        if not event["session"].get("x_yunshu_duplex"):
                            raise RuntimeError("server did not advertise duplex")
                    if event["type"] == "session.updated":
                        await ws.send(json.dumps(dict(type="response.create")))
                    if event["type"] == "x_yunshu.duplex.ready":
                        ready.set()
                    if event["type"] == "x_yunshu.duplex.step":
                        progress.set()
                        if event["index"] % 60 == 0:  # the queue ends a silent job
                            print(name, "second", event["index"], flush=True)
                    if event["type"] == "response.function_call_arguments.done":
                        if event.get("name") != "clock":
                            raise RuntimeError(
                                "unexpected tool; only a local clock is supplied"
                            )
                        await ws.send(
                            json.dumps(
                                dict(
                                    type="conversation.item.create",
                                    item=dict(
                                        type="function_call_output",
                                        call_id=event["call_id"],
                                        output="現在是下午三點。",
                                    ),
                                )
                            )
                        )

            reader = asyncio.create_task(read())
            try:
                await ws.send(
                    json.dumps(
                        dict(
                            type="session.update",
                            session=dict(
                                voice=voice,
                                instructions="請用繁體中文簡短回答，聽到問題後再回答。需要時間時使用 clock 工具。",
                                tools=[
                                    dict(
                                        type="function",
                                        name="clock",
                                        description="取得現在時間",
                                        parameters=dict(type="object", properties={}),
                                    )
                                ],
                                turn_detection=None,
                                input_audio_transcription=None,
                            ),
                        ),
                        ensure_ascii=False,
                    )
                )

                async def wait_event(flag, timeout):
                    waiter = asyncio.create_task(flag.wait())
                    try:
                        done, _ = await asyncio.wait(
                            {reader, waiter},
                            timeout=timeout,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if reader in done:
                            await reader
                            raise RuntimeError("Realtime reader ended early")
                        if waiter not in done:
                            raise TimeoutError("duplex progress timed out")
                    finally:
                        waiter.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await waiter

                await wait_event(ready, 600)
                started = time.monotonic()
                # Repeat the supplied question every 30 seconds, with silence in
                # between. Feed at wall-clock rate; a backlog is a failure, never
                # hidden by slowing the test's microphone down.
                period = max(30, (len(pcm) + 31999) // 32000 + 5)
                for index in range(seconds):
                    await asyncio.sleep(max(0, started + index + 1 - time.monotonic()))
                    if reader.done():
                        await reader
                        raise RuntimeError("Realtime reader ended early")
                    at = (index % period) * 32000
                    chunk = pcm[at : at + 32000].ljust(32000, b"\0")
                    await ws.send(
                        json.dumps(
                            dict(
                                type="input_audio_buffer.append",
                                audio=base64.b64encode(at_24k(chunk)).decode(),
                            )
                        )
                    )
                while len(capture.steps) < seconds:
                    progress.clear()
                    await wait_event(progress, 60)
                await ws.send(json.dumps(dict(type="response.cancel")))
            finally:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader
    with wave.open(str(out / f"{name}.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(capture.pcm)
    summary = dict(
        **capture.summary(),
        wav=f"{name}.wav",
        name=name,
        stream_started_monotonic=started,
    )
    if not capture.onsets or not capture.text.strip():
        raise RuntimeError(f"{name}: no spoken reply; inspect the trace")
    return summary


async def chats(url, model, stop, rows, max_requests=None):
    async with httpx.AsyncClient(base_url=url, timeout=120, trust_env=False) as client:
        while not stop.is_set():
            started = time.monotonic()
            first, tokens = None, 0
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json=dict(
                    model=model,
                    messages=[
                        dict(role="user", content="用繁體中文列出十種臺灣的水果。")
                    ],
                    max_tokens=96,
                    temperature=0,
                    stream=True,
                ),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: ") and line[6:] != "[DONE]":
                        event = json.loads(line[6:])
                        if "error" in event:
                            raise RuntimeError(str(event))
                        choices = event.get("choices") or []
                        if choices and choices[0].get("delta", {}).get("content"):
                            first = (
                                first
                                if first is not None
                                else time.monotonic() - started
                            )
                            tokens += 1
            rows.append(
                dict(
                    ttft_s=first,
                    total_s=time.monotonic() - started,
                    content_events=tokens,
                )
            )
            if first is None:
                raise RuntimeError("chat beside live rows returned no text")
            if max_requests is not None and len(rows) >= max_requests:
                return
            await asyncio.sleep(0.05)


async def memory(url, stop, rows):
    async with httpx.AsyncClient(base_url=url, timeout=30, trust_env=False) as client:
        while not stop.is_set():
            response = await client.get("/debug/system")
            response.raise_for_status()
            body = response.json()
            import psutil

            rows.append(
                dict(
                    at_s=time.monotonic(),
                    active_bytes=body["gpu"]["active_bytes"],
                    rss_bytes=psutil.Process(body["pid"]).memory_info().rss,
                )
            )
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), 5)


async def interruption(url, model, pcm, question_end_ms, voice):
    """A stop button, then a person who talks over the reply: how long until the sound ends."""
    from websockets.asyncio.client import connect

    target = (
        url.replace("http://", "ws://") + "/v1/realtime?" + urlencode({"model": model})
    )
    seen: asyncio.Queue = asyncio.Queue()
    outbox = bytearray()
    sound = ("response.audio.delta", "response.output_audio.delta")

    async with connect(target, proxy=None, open_timeout=60, max_size=2 << 20) as ws:

        async def read():
            async for raw in ws:
                event = json.loads(raw)
                if event["type"] == "error":
                    raise RuntimeError(str(event))
                seen.put_nowait((time.monotonic(), event["type"], event))

        async def microphone():
            started, index = time.monotonic(), 0
            while True:
                index += 1
                await asyncio.sleep(max(0, started + index - time.monotonic()))
                chunk = bytes(outbox[:32000]).ljust(32000, b"\0")
                del outbox[:32000]
                audio = base64.b64encode(at_24k(chunk)).decode()
                await ws.send(
                    json.dumps(dict(type="input_audio_buffer.append", audio=audio))
                )

        async def until(*kinds, timeout=60):
            async with asyncio.timeout(timeout):
                while True:
                    at, kind, event = await seen.get()
                    if kind in kinds:
                        return at, kind, event

        async def drain(seconds):
            events, end = [], time.monotonic() + seconds
            while (left := end - time.monotonic()) > 0:
                try:
                    events.append(await asyncio.wait_for(seen.get(), left))
                except TimeoutError:
                    break
            return events

        reader, feeder = asyncio.create_task(read()), None
        try:
            await ws.send(
                json.dumps(
                    dict(
                        type="session.update",
                        session=dict(
                            voice=voice,
                            instructions="請用繁體中文詳細回答，聽到問題後再回答。",
                            turn_detection=None,
                            input_audio_transcription=None,
                        ),
                    )
                )
            )
            await until("session.updated")
            await ws.send(json.dumps(dict(type="response.create")))
            await until("x_yunshu.duplex.ready", timeout=600)
            feeder = asyncio.create_task(microphone())

            outbox.extend(pcm)
            await until(*sound)
            await asyncio.sleep(1.5)
            pressed = time.monotonic()
            await ws.send(json.dumps(dict(type="response.cancel")))
            done_at, _, done = await until("response.done")
            after = [e for e in await drain(4) if e[1] in sound]
            button = dict(
                status=done["response"]["status"],
                stop_s=done_at - pressed,
                audio_events_after=len(after),
            )

            outbox.clear()
            outbox.extend(pcm)
            first_at, _, _ = await until(*sound, timeout=60)
            await asyncio.sleep(1.0)
            spoken_over = time.monotonic()
            outbox.extend(pcm)
            last, status = first_at, None
            async with asyncio.timeout(90):
                while status is None:
                    at, kind, event = await seen.get()
                    if kind in sound:
                        last = at
                    elif kind == "response.done":
                        status = event["response"]["status"]
            voice_over = dict(
                status=status,
                ended_before_the_talker_started=last < spoken_over,
                sound_stopped_after_s=max(0.0, last - spoken_over),
            )
        finally:
            for task in (feeder, reader):
                if task:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
    return dict(button=button, voice=voice_over)


def memory_summary(rows, since=0):
    warm = [r for r in rows if r["at_s"] >= since + 30]
    if len(warm) < 3:
        return None
    times = np.array([r["at_s"] for r in warm])
    result = {}
    for key in ("active_bytes", "rss_bytes"):
        values = np.array([r[key] for r in warm])
        result[key] = dict(
            min=int(values.min()),
            max=int(values.max()),
            last_minus_first=int(values[-1] - values[0]),
            slope_bytes_per_minute=float(np.polyfit(times, values, 1)[0] * 60),
        )
    return result


async def generation(url, model, args):
    pcm = recording(args.input_wav)
    cases, scenarios = [], []
    baseline_chat = []
    await chats(url, model, asyncio.Event(), baseline_chat, max_requests=2)
    interrupted = await interruption(url, model, pcm, args.question_end_ms, args.voice)
    print(json.dumps(interrupted), flush=True)
    for name, count, seconds in (
        ("one", 1, args.measure_seconds),
        ("two", 2, args.measure_seconds),
        ("soak", 1, args.seconds),
    ):
        stop, chat_rows, memory_rows = asyncio.Event(), [], []
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(chats(url, model, stop, chat_rows))
                group.create_task(memory(url, stop, memory_rows))
                results = [
                    group.create_task(
                        live(
                            url,
                            model,
                            pcm,
                            seconds,
                            args.out,
                            f"{name}-{i + 1}",
                            args.question_end_ms,
                            args.voice,
                        )
                    )
                    for i in range(count)
                ]
                for task in results:
                    await task
                stop.set()
        finally:
            stop.set()
            (args.out / f"{name}-memory.json").write_text(
                json.dumps(memory_rows, indent=2) + "\n"
            )
            (args.out / f"{name}-chat.json").write_text(
                json.dumps(chat_rows, indent=2) + "\n"
            )
        for task in results:
            cases.append(dict(**task.result(), index=len(cases) + 1))
        scenarios.append(
            dict(
                name=name,
                sessions=count,
                input_seconds=seconds,
                chat=chat_rows,
                memory_after_30s=memory_summary(
                    memory_rows,
                    since=min(
                        task.result()["stream_started_monotonic"] for task in results
                    ),
                ),
            )
        )
        (args.out / "generation.json").write_text(
            json.dumps(
                dict(
                    model=model,
                    input_wav=str(args.input_wav),
                    question_end_ms=args.question_end_ms,
                    cases=cases,
                    scenarios=scenarios,
                    baseline_chat=baseline_chat,
                    interruption=interrupted,
                    qualification="lead review required; this script does not promote senses.py",
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        print(json.dumps(scenarios[-1], ensure_ascii=False), flush=True)


def serve(args):
    scrub(in_place=True)
    if not args.readback_from:
        # Only this disposable child advertises the unqualified capability.
        from yunshu_engine.arch.formats import senses

        original = senses.of

        def qualified(config, **kwargs):
            result = original(config, **kwargs)
            return replace(result, served_full_duplex=result.full_duplex)

        senses.of = qualified
    import uvicorn

    from yunshu_gateway.main import app

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


@contextlib.contextmanager
def isolated_server(args):
    """A server of this checkout on a free port of this machine, with the duplex gate open, over one local model."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--serve",
        "--model",
        str(args.model),
        "--out",
        str(args.out),
        "--port",
        str(port),
    ]
    if getattr(args, "readback_from", None):
        command.extend(["--readback-from", str(args.readback_from)])
    with (args.out / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=server_env(
                declared={
                    "PYTHONPATH": str(ROOT / "python"),
                    "YUNSHU_MODEL": str(args.model.resolve()),
                    "YUNSHU_AUTH_DISABLED": "true",
                    "YUNSHU_APC_DISK": "0",
                    "YUNSHU_DEBUG_ROUTES": "1",  # /debug/system for the memory curve
                    **getattr(args, "env", {}),  # another check's own settings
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
                            (m for m in listed if m.endswith(args.model.name)),
                            listed[0],
                        )
                        break
                    except (httpx.HTTPError, IndexError):
                        time.sleep(1)
                yield client, model
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()  # only the child this harness owns
                proc.wait(timeout=30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--input-wav", type=Path)
    parser.add_argument("--question-end-ms", type=int)
    parser.add_argument("--voice", default="zh")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--measure-seconds", type=int, default=60)
    parser.add_argument("--readback-from", type=Path)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=18768, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.port == 8000:
        parser.error("production port 8000 is forbidden")
    if args.serve:
        serve(args)
        return 0
    if not args.model.is_dir():
        parser.error("model must be a local checkpoint (no downloads)")
    if not args.readback_from:
        if not args.input_wav or args.question_end_ms is None:
            parser.error("generation needs --input-wav and --question-end-ms")
        pcm = recording(args.input_wav)
        if not 0 < args.question_end_ms <= len(pcm) / 32:
            parser.error("question end must lie within the recording")
        if min(args.seconds, args.measure_seconds) < (len(pcm) + 31999) // 32000 + 5:
            parser.error(
                "each scenario must include the recording and at least five seconds of silence"
            )
    args.out.mkdir(parents=True, exist_ok=True)
    with isolated_server(args) as (client, model):
        if args.readback_from:
            from scripts.realmodel.check_spoken_answer import readback

            readback(client, model, args.readback_from, args.out)
        else:
            asyncio.run(generation(str(client.base_url).rstrip("/"), model, args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
