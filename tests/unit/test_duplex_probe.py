"""Qualification measurements have known units and do not claim audio playback hardware."""

import base64
import wave

import numpy as np
import pytest
from scripts.realmodel.check_duplex import (
    Capture,
    live,
    main,
    memory_summary,
    recording,
)


def test_onset_uses_fifo_playback_and_sample_offset_not_packet_arrival():
    capture = Capture(1.0)
    sound = np.zeros(24000, dtype="<i2")
    sound[2400] = 10
    event = {
        "type": "response.output_audio.delta",
        "delta": base64.b64encode(sound.tobytes()).decode(),
    }
    saved = capture.take(event, 1.4)
    capture.take(event, 1.5)
    capture.take(
        {"type": "response.output_audio_transcript.delta", "delta": "臺灣"}, 1.5
    )
    capture.take(
        {
            "type": "x_yunshu.duplex.step",
            "index": 1,
            "elapsed_ms": 500,
            "owned_tensor_bytes": 42,
        },
        1.6,
    )
    result = capture.summary()
    assert capture.onsets == [1.5, 2.5]
    assert result["first_sound_after_question_s"] == 0.5
    assert result["audio_s"] == 2 and result["text"] == "臺灣"
    assert result["step_rtf"]["p95"] == 0.5
    assert result["completion_lag_s"]["p50"] == pytest.approx(0.6)
    assert saved["delta"] == "<24000 samples saved to WAV>"


def test_memory_excludes_model_and_codec_initialization():
    rows = [
        dict(at_s=i, active_bytes=10 * i if i < 40 else 400, rss_bytes=1000)
        for i in range(0, 100, 5)
    ]
    result = memory_summary(rows, since=10)
    assert result["active_bytes"]["min"] == result["active_bytes"]["max"] == 400
    assert abs(result["active_bytes"]["slope_bytes_per_minute"]) < 1e-10
    assert memory_summary(rows, since=100) is None


def test_recording_requires_mono_16khz_pcm16(tmp_path):
    path = tmp_path / "voice.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0" * 32000)
    assert len(recording(path)) == 32000
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0" * 32000)
    with pytest.raises(ValueError, match="mono PCM16"):
        recording(path)


def test_probe_refuses_production_port_before_starting_any_server(tmp_path):
    with pytest.raises(SystemExit) as stop:
        main(["--model", str(tmp_path), "--out", str(tmp_path), "--port", "8000"])
    assert stop.value.code == 2


@pytest.mark.asyncio
async def test_probe_runs_the_wire_exchange_and_saves_the_heard_audio(
    tmp_path, monkeypatch
):
    import asyncio
    import json

    import websockets.asyncio.client

    class Socket:
        def __init__(self):
            self.queue = asyncio.Queue()
            self.sent = []

        async def __aenter__(self):
            await self.queue.put(
                {
                    "type": "session.created",
                    "session": {"x_yunshu_duplex": {"step_ms": 1000}},
                }
            )
            return self

        async def __aexit__(self, *args):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            return json.dumps(await self.queue.get())

        async def send(self, raw):
            event = json.loads(raw)
            self.sent.append(event)
            if event["type"] == "session.update":
                await self.queue.put({"type": "session.updated"})
            if event["type"] == "response.create":
                await self.queue.put({"type": "x_yunshu.duplex.ready"})
            if event["type"] == "input_audio_buffer.append":
                sound = np.ones(24000, dtype="<i2") * 10
                await self.queue.put(
                    {
                        "type": "response.output_audio.delta",
                        "delta": base64.b64encode(sound.tobytes()).decode(),
                    }
                )
                await self.queue.put(
                    {"type": "response.output_audio_transcript.delta", "delta": "臺灣"}
                )
                await self.queue.put(
                    {
                        "type": "response.function_call_arguments.done",
                        "call_id": "clock_1",
                        "name": "clock",
                    }
                )
                await self.queue.put(
                    {
                        "type": "x_yunshu.duplex.step",
                        "index": 1,
                        "elapsed_ms": 50,
                        "owned_tensor_bytes": 1000,
                    }
                )

    socket = Socket()
    monkeypatch.setattr(
        websockets.asyncio.client, "connect", lambda *args, **kwargs: socket
    )
    result = await live(
        "http://127.0.0.1:18768", "tiny", b"\0" * 32000, 1, tmp_path, "one", 500, "zh"
    )
    assert result["completed_seconds"] == 1 and result["text"] == "臺灣"
    assert result["first_sound_after_question_s"] >= 0.5
    assert socket.sent[-1]["type"] == "response.cancel"
    assert any(e["type"] == "conversation.item.create" for e in socket.sent)
    with wave.open(str(tmp_path / "one.wav")) as wav:
        assert wav.getnframes() == 24000 and wav.getframerate() == 24000
    with (tmp_path / "one.jsonl").open() as trace:
        recorded = [json.loads(line)["event"] for line in trace]
    audio = [e for e in recorded if e["type"] == "response.output_audio.delta"]
    assert audio[0]["delta"] == "<24000 samples saved to WAV>"


@pytest.mark.asyncio
async def test_probe_times_the_stop_button_and_a_person_talking_over(monkeypatch):
    import asyncio
    import json

    import websockets.asyncio.client
    from scripts.realmodel.check_duplex import interruption

    class Socket:
        def __init__(self):
            self.queue = asyncio.Queue()
            self.appends = 0
            self.pressed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            return json.dumps(await self.queue.get())

        def put(self, kind, **words):
            self.queue.put_nowait({"type": kind, **words})

        async def send(self, raw):
            event = json.loads(raw)
            kind = event["type"]
            if kind == "session.update":
                self.put("session.updated")
            elif kind == "response.create":
                self.put("x_yunshu.duplex.ready")
            elif kind == "response.cancel":
                self.pressed = True
                self.put("response.done", response={"status": "cancelled"})
            elif kind == "input_audio_buffer.append":
                self.put("response.audio.delta", delta="")
                if self.pressed:
                    self.appends += 1
                    if self.appends == 8:  # after the quiet time the probe listens to
                        self.put("response.done", response={"status": "completed"})

    monkeypatch.setattr(
        websockets.asyncio.client, "connect", lambda *args, **kwargs: Socket()
    )
    result = await asyncio.wait_for(
        interruption("http://127.0.0.1:18768", "tiny", b"\0" * 32000, 500, "zh"), 30
    )
    assert result["button"]["status"] == "cancelled"
    assert result["voice"]["status"] == "completed"
    assert result["voice"]["sound_stopped_after_s"] >= 0
