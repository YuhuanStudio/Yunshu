"""MS-137: the head-of-line probe's pure parts and request shapes (T0, no server)."""

from __future__ import annotations

import io
import wave

import pytest

from yunshu_verify import hol


def test_the_gap_inside_the_interferer_window_is_the_one_that_counts():
    times = [0.0, 0.1, 0.2, 0.3, 4.3, 4.4, 4.5, 20.0]  # a 4 s stall ends at 4.3; a late gap ends outside the window and its tail
    s = hol.window_stats(times, start=0.25, end=4.0, tail=0.5)
    assert s["max_gap_s"] == pytest.approx(4.0) and s["n_inside"] == 4
    assert s["median_outside_s"] == pytest.approx(0.1) and s["max_outside_s"] == pytest.approx(15.5)
    assert hol.stall_factor(s) == 40.0


def test_a_stream_alone_has_no_window_and_no_stall_factor():
    s = hol.window_stats([0.0, 0.1, 0.2], 1e18, 1e18)
    assert s["max_gap_s"] is None and hol.stall_factor(s) is None


def test_summary_takes_the_worst_gap_and_the_share_of_the_interferer_it_stalled():
    runs = [{"max_gap_s": 2.0, "interferer_s": 4.0, "median_outside_s": 0.02}, {"max_gap_s": 3.0, "interferer_s": 4.0, "median_outside_s": 0.02}]
    s = hol.summarize(runs)
    assert s["worst_gap_s"] == 3.0 and s["median_gap_s"] == 2.5 and s["stalled_share"] == 0.75


def test_the_asr_fixture_is_a_thirty_second_mono_wav():
    with wave.open(io.BytesIO(hol.wav_30s()), "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == 16000 and w.getnframes() == 30 * 16000


class Client:
    def __init__(self, code=200):
        self.calls, self.code = [], code

    def post(self, path, **kw):
        self.calls.append((path, kw))

        class R:
            status_code = self.code
            text = "boom"

        return R()


IDS = {"image": "z", "tts": "t", "rerank": "r", "asr": "a"}


def test_every_interferer_hits_its_route_with_its_model():
    c = Client()
    for kind in hol.INTERFERERS:
        hol.interfere(c, kind, IDS, b"RIFF")
    paths = [p for p, _ in c.calls]
    assert paths == ["/v1/images/generations", "/v1/images/generations", "/v1/audio/speech", "/v1/rerank", "/v1/audio/transcriptions"]
    assert c.calls[0][1]["json"]["size"] == "1024x1024" and c.calls[1][1]["json"]["size"] == "512x512"
    assert len(c.calls[3][1]["json"]["documents"]) == 32 and c.calls[4][1]["data"]["model"] == "a"


def test_an_interferer_that_does_not_answer_200_is_an_error_not_a_quiet_result():
    with pytest.raises(RuntimeError, match="tts -> 500"):
        hol.interfere(Client(500), "tts", IDS, b"")
    with pytest.raises(ValueError):
        hol.interfere(Client(), "nope", IDS, b"")


def test_served_ids_map_directory_names_to_served_ids():
    class C:
        def get(self, p):
            class R:
                @staticmethod
                def json():
                    return {"data": [{"id": "Qwen/Z-Image"}, {"id": "other"}]}

            return R()

    assert hol.served_ids(C(), {"Z-Image": None, "missing": None}) == {"Z-Image": "Qwen/Z-Image", "missing": "missing"}


def test_describe_skips_the_lane_stamps_the_queue_adds_to_every_dict():
    row = {"summary": {"interferer_wall_s": 1.0, "worst_gap_s": 1.1, "median_gap_s": 1.0, "stalled_share": 1.1}, "runs": []}
    res = {"baseline": [{"median_outside_s": 0.002, "max_outside_s": 0.09}], "steps": 8, "failures": [],
           "scenarios": {"tts": row, "device": "m5", "remote_host": None},
           "image_step": {"512x512": {"per_step_s": 0.4, "wall_s": 3.2}, "device": "m5"}}  # fmt: skip
    out = hol.describe(res)
    assert "tts" in out and "z-image 512x512" in out and "device" not in out
