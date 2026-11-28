"""MS-137: the head-of-line probe's pure parts and request shapes (T0, no server)."""

from __future__ import annotations

import io
import wave

import pytest

from yunshu_verify import hol


def test_the_gap_inside_the_interferer_window_is_the_one_that_counts():
    times = [
        0.0,
        0.1,
        0.2,
        0.3,
        4.3,
        4.4,
        4.5,
        20.0,
    ]  # a 4 s stall ends at 4.3; a late gap ends outside the window and its tail
    s = hol.window_stats(times, start=0.25, end=4.0, tail=0.5)
    assert s["max_gap_s"] == pytest.approx(4.0) and s["n_inside"] == 4
    assert s["median_outside_s"] == pytest.approx(0.1) and s[
        "max_outside_s"
    ] == pytest.approx(15.5)
    assert hol.stall_factor(s) == 40.0


def test_a_stream_alone_has_no_window_and_no_stall_factor():
    s = hol.window_stats([0.0, 0.1, 0.2], 1e18, 1e18)
    assert s["max_gap_s"] is None and hol.stall_factor(s) is None


def test_summary_takes_the_worst_gap_and_the_share_of_the_interferer_it_stalled():
    runs = [
        {"max_gap_s": 2.0, "interferer_s": 4.0, "median_outside_s": 0.02},
        {"max_gap_s": 3.0, "interferer_s": 4.0, "median_outside_s": 0.02},
    ]
    s = hol.summarize(runs)
    assert (
        s["worst_gap_s"] == 3.0
        and s["median_gap_s"] == 2.5
        and s["stalled_share"] == 0.75
    )


def test_the_asr_fixture_is_a_thirty_second_mono_wav():
    with wave.open(io.BytesIO(hol.wav_30s()), "rb") as w:
        assert (
            w.getnchannels() == 1
            and w.getframerate() == 16000
            and w.getnframes() == 30 * 16000
        )


class Client:
    def __init__(self, code=200, body=None):
        self.calls, self.code, self.body = [], code, body or {}

    def post(self, path, **kw):
        self.calls.append((path, kw))
        outer = self

        class R:
            status_code = outer.code
            text = "boom"
            content = hol.wav_30s(1)

            @staticmethod
            def json():
                return outer.body

        return R()


IDS = {"image": "z", "tts": "t", "rerank": "r", "asr": "a", "chat": "c"}
BODIES = {
    "image_1024": {"data": [{"b64_json": "AAAA"}]},
    "image_512": {"data": [{"b64_json": "AAAA"}]},
    "rerank_32": {"results": [{"index": 0, "relevance_score": 0.5}]},
    "prefill_32k": {
        "usage": {"prompt_tokens": 32800, "prompt_tokens_details": {"cached_tokens": 0}}
    },
}


def test_every_interferer_hits_its_route_with_its_model():
    calls = {}
    for kind in hol.INTERFERERS:
        cl = Client(body=BODIES.get(kind))
        hol.interfere(cl, kind, IDS, b"RIFF", "a long prompt")
        calls[kind] = cl.calls[0]
    assert [calls[k][0] for k in hol.INTERFERERS] == [
        "/v1/images/generations",
        "/v1/images/generations",
        "/v1/audio/speech",
        "/v1/rerank",
        "/v1/audio/transcriptions",
        "/v1/chat/completions",
    ]
    assert (
        calls["image_1024"][1]["json"]["size"] == "1024x1024"
        and calls["image_512"][1]["json"]["size"] == "512x512"
    )
    assert (
        len(calls["rerank_32"][1]["json"]["documents"]) == 32
        and calls["asr_30s"][1]["data"]["model"] == "a"
    )
    assert (
        calls["tts"][1]["json"]["model"] == "t"
        and calls["prefill_32k"][1]["json"]["model"] == "c"
    )


def test_the_probe_uses_kokoro_for_tts_and_the_mixed_load_has_a_32k_prefill():
    assert hol.MODEL_IDS["tts"] == "kokoro-82m-bf16"
    assert set(hol.MIXED) == {"image_1024", "tts", "rerank_32", "prefill_32k"} and set(
        hol.MIXED
    ) <= set(hol.INTERFERERS)


def test_an_interferer_that_does_not_answer_200_is_an_error_not_a_quiet_result():
    with pytest.raises(RuntimeError, match="tts -> 500"):
        hol.interfere(Client(500), "tts", IDS, b"")
    with pytest.raises(ValueError):
        hol.interfere(Client(), "nope", IDS, b"")
    with pytest.raises(ValueError, match="needs a prompt"):
        hol.interfere(Client(body=BODIES["prefill_32k"]), "prefill_32k", IDS, b"")


def test_the_digest_of_an_output_is_what_a_loaded_run_is_compared_to():
    a = hol.interfere(Client(body=BODIES["image_1024"]), "image_1024", IDS, b"")
    b = hol.interfere(
        Client(body={"data": [{"b64_json": "AAAB"}]}), "image_1024", IDS, b""
    )
    assert a["digest"] and a["digest"] != b["digest"]
    assert hol.interfere(
        Client(body=BODIES["prefill_32k"]), "prefill_32k", IDS, b"", "x"
    )["usage"] == {"prompt_tokens": 32800, "cached_tokens": 0}


def test_a_prefill_that_was_short_or_cached_did_not_stress_the_scheduler():
    assert (
        hol.check_prefill({"usage": {"prompt_tokens": 32800, "cached_tokens": 0}})
        is None
    )
    assert "counted 900" in hol.check_prefill(
        {"usage": {"prompt_tokens": 900, "cached_tokens": 0}}
    )
    assert "prefix cache" in hol.check_prefill(
        {"usage": {"prompt_tokens": 32800, "cached_tokens": 32000}}
    )
    assert hol.check_prefill({}) is not None


def test_prefill_text_reaches_the_token_count_and_differs_per_nonce():
    class Tok:
        def encode(self, t):
            return t.split()

    a, b = hol.prefill_text(Tok(), "a", 500), hol.prefill_text(Tok(), "b", 500)
    assert len(Tok().encode(a)) >= 500 and not a.startswith(b[:5]) and a != b


def test_percentiles_and_the_window_report_p50_p99():
    assert (
        hol.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50) == 5
        and hol.percentile([1, 2, 3], 99) == 3
        and hol.percentile([], 50) is None
    )
    s = hol.window_stats([0.0, 1.0, 2.0, 3.0, 4.0, 9.0], start=0.5, end=9.0, tail=0)
    assert s["max_gap_s"] == 5.0 and s["p50_gap_s"] == 1.0 and s["p99_gap_s"] == 5.0


def _res(worst, failures=()):
    return {
        "scenarios": {
            "image_1024": {"summary": {"worst_gap_s": worst}},
            "device": "m5",
        },
        "failures": list(failures),
    }


def test_the_verdict_fails_closed_on_a_long_gap_a_missing_gap_and_recorded_failures():
    assert hol.verdict(_res(1.5)) == []
    assert "15.07 s > target 3.0" in hol.verdict(_res(15.07))[0]
    assert "no stream gap was measured" in hol.verdict(_res(None))[0]
    assert hol.verdict(_res(1.0, ["x"])) == ["x"]


def test_served_ids_map_directory_names_to_served_ids():
    class C:
        def get(self, p):
            class R:
                @staticmethod
                def json():
                    return {"data": [{"id": "Qwen/Z-Image"}, {"id": "other"}]}

            return R()

    assert hol.served_ids(C(), {"Z-Image": None, "missing": None}) == {
        "Z-Image": "Qwen/Z-Image",
        "missing": "missing",
    }


def test_describe_skips_the_lane_stamps_the_queue_adds_to_every_dict():
    row = {
        "summary": {
            "interferer_wall_s": 1.0,
            "worst_gap_s": 1.1,
            "p99_gap_s": 1.1,
            "median_gap_s": 1.0,
            "stalled_share": 1.1,
        },
        "runs": [],
    }
    res = {"baseline": [{"median_outside_s": 0.002, "max_outside_s": 0.09}], "steps": 8, "failures": [],
           "scenarios": {"tts": row, "device": "m5", "remote_host": None},
           "image_step": {"512x512": {"per_step_s": 0.4, "wall_s": 3.2, "fixed_s": 0.1}, "device": "m5"}}  # fmt: skip
    out = hol.describe(res)
    assert "tts" in out and "z-image 512x512" in out and "device" not in out
    assert "HOL-PROBE FAIL" in out  # no verdict key: not a pass


def test_a_stream_that_ends_before_the_interferers_return_is_a_failure():

    class Stream:
        def __init__(self, n):
            self.n = n

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        status_code = 200

        def iter_lines(self):
            import time

            for _ in range(self.n):
                yield 'data: {"choices":[{"delta":{"content":"x"}}]}'
                time.sleep(0.001)
            yield 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}'

    class C(Client):
        def stream(self, *a, **k):
            return Stream(25)

    hol.FIRE_AFTER_S, old = 0.0, hol.FIRE_AFTER_S
    try:
        out = hol.run_scenario(
            C(body=BODIES["rerank_32"]),
            "c",
            "rerank_32",
            ("rerank_32",),
            {"ids": IDS, "wav": b"", "tokenizer": None, "idle_digest": {}},
        )
    finally:
        hol.FIRE_AFTER_S = old
    assert any("outlast" in f for f in out["failures"])


def test_log_excerpt_drops_status_polling_and_keeps_the_tail(tmp_path):
    f = tmp_path / "s.log"
    f.write_text(
        "\n".join(["GET /v1/yunshu/status 200"] * 5 + [f"line {i}" for i in range(60)])
    )
    out = hol.log_excerpt(f, 10)
    assert out == [f"line {i}" for i in range(50, 60)]
    assert "unreadable" in hol.log_excerpt(tmp_path / "missing")[0]


def test_a_stream_that_never_finishes_is_a_hung_finding_with_the_server_log(
    tmp_path, monkeypatch, capsys
):
    import time as _t

    monkeypatch.setattr(hol.Hol, "STREAM_JOIN_S", 0.2)
    monkeypatch.setattr(hol.Hol, "HEARTBEAT_S", 0.05)
    monkeypatch.setattr(hol, "FIRE_AFTER_S", 0.0)
    log = tmp_path / "s.log"
    log.write_text("boom in the engine\n")

    class Stream:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_lines(self):
            for _ in range(30):
                yield 'data: {"choices":[{"delta":{"content":"x"}}]}'
            _t.sleep(5)  # the hang

    class C(Client):
        def stream(self, *a, **k):
            return Stream()

    out = hol.run_scenario(
        C(body=BODIES["rerank_32"]),
        "c",
        "rerank_32",
        ("rerank_32",),
        {
            "ids": IDS,
            "wav": b"",
            "tokenizer": None,
            "idle_digest": {},
            "server_log": str(log),
        },
    )
    assert any(
        f.startswith("HUNG rerank_32: stream still running") for f in out["failures"]
    )
    assert out["server_log_excerpt"] == ["boom in the engine"]
    assert "[hol " in capsys.readouterr().out  # heartbeats reached stdout


def test_a_tts_reply_is_compared_by_its_wav_shape_not_its_noisy_samples():
    def wav(samples: bytes) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(samples)
        return buf.getvalue()

    a, b = wav(b"\x01\x00" * 100), wav(b"\x07\x00" * 100)
    assert a != b and hol.tts_signature(a) == hol.tts_signature(b)
    assert hol.tts_signature(a) != hol.tts_signature(wav(b"\x01\x00" * 101))
