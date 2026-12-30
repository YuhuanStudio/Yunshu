"""The lead's HTTP check records wire errors, latency, sound and normalized readback."""

import base64
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

SPEC = importlib.util.spec_from_file_location(
    "spoken_check",
    Path(__file__).parents[2] / "scripts/realmodel/check_spoken_answer.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_forty_balanced_readback_prompts_and_unicode_normalizer():
    assert len(probe.ZH) == len(probe.EN) == 20
    assert probe.normalized("天空是藍色，臺灣！", "zh") == list("天空是蓝色台湾")
    assert probe.normalized("We meet at NINE, tomorrow!", "en") == [
        "we",
        "meet",
        "at",
        "nine",
        "tomorrow",
    ]
    assert probe.errors(list("abcd"), list("abxcd")) == 1
    assert probe.errors(["we", "meet"], ["you", "meet"]) == 1


@pytest.mark.parametrize("chat", [True, False])
def test_stream_records_written_text_sound_rate_and_first_sound(chat):
    audio = base64.b64encode(b"\x00\x01" * 20).decode()
    events = (
        [
            {"choices": [{"delta": {"content": "written"}}]},
            {"choices": [{"delta": {"audio": {"data": audio}}}]},
        ]
        if chat
        else [
            {"type": "text", "delta": "written"},
            {"type": "audio", "delta": audio, "sr": 24000},
        ]
    )
    content = (
        "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=content)),
        base_url="http://local",
    ) as client:
        row, pcm = probe.stream_reply(client, "/stream", {}, chat=chat)
    assert row["text"] == "written" and pcm == b"\x00\x01" * 20
    assert row["first_audio_s"] >= row["first_text_s"] >= 0
    assert row["audio_s"] == 20 / 24000 and row["rtf"] > 0


def test_a_broken_stream_is_not_accepted_as_a_measurement():
    for content in (
        'data: {"type":"error", "message":"missing voice"}\n\n',
        'data: {"type":"text", "delta":"only part"}\n\n',
    ):
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, text=content)
            ),
            base_url="http://local",
        ) as client:
            with pytest.raises(RuntimeError):
                probe.stream_reply(client, "/stream", {})


def test_probe_refuses_production_port_before_starting_a_server(tmp_path):
    with pytest.raises(SystemExit):
        probe.main(["--model", str(tmp_path), "--out", str(tmp_path), "--port", "8000"])


def test_first_sound_includes_the_playback_time_of_an_earlier_silent_piece():
    silence = base64.b64encode(b"\0\0" * 24000).decode()
    voice = base64.b64encode(b"\0\x01" * 20).decode()
    events = [
        {"type": "text", "delta": "hello"},
        {"type": "audio", "delta": silence, "sr": 24000},
        {"type": "audio", "delta": voice, "sr": 24000},
    ]
    content = (
        "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=content)),
        base_url="http://local",
    ) as client:
        row, _ = probe.stream_reply(client, "/stream", {})
    assert row["first_sound_s"] >= row["first_audio_s"] + 1
