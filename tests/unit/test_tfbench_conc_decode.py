"""Decode-only concurrency cell (tfbench --part conc_decode): c4 / c8 after a warm prefill, so batching differences show
(the conc cells send n cold prompts and every engine lands prefill-bound at 37-45 tok/s, 2026-11-26 direction run)."""

from __future__ import annotations

import json
import threading
import types

import pytest

from tests.support.harness_path import use_harness

use_harness()
import tfbench as tb  # noqa: E402


def _r(ttft=0.05, total=5.0, ct=512, pt=8192, cached=8192, dec=102.4):
    return {
        "ttft_s": ttft,
        "total_s": total,
        "ct": ct,
        "pt": pt,
        "cached": cached,
        "dec_tps": dec,
        "sha": "x",
        "finish": "length",
        "temperature": 0,
        "_text": "t",
    }


def test_verdict_accepts_a_warm_overlapping_pass():
    rs = [_r() for _ in range(4)]
    fields, problems = tb.conc_decode_verdict(rs, 5.0, 4)
    assert problems == []
    assert fields["sum_dec_tps"] == pytest.approx(409.6)
    assert fields["decode_overlap_s"] == pytest.approx(4.95)
    assert fields["cached_frac_min"] == 1.0


def test_verdict_refuses_a_cold_request():
    rs = [_r(), _r(cached=0)]
    _, problems = tb.conc_decode_verdict(rs, 5.0, 2)
    assert any("not warm" in p for p in problems)


def test_verdict_refuses_a_prefill_bound_pass():
    rs = [_r(ttft=3.0, total=5.0) for _ in range(2)]
    _, problems = tb.conc_decode_verdict(rs, 5.0, 2)
    assert any("prefill-bound" in p for p in problems)


def test_verdict_refuses_serialised_streams():
    # request 0 ended (1 s) before request 1 produced a token (1.2 s): a queue, not a batch
    rs = [_r(ttft=0.05, total=1.0), _r(ttft=1.2, total=2.0)]
    _, problems = tb.conc_decode_verdict(rs, 8.0, 2)
    assert any("no decode overlap" in p for p in problems)


def _args(**kw):
    base = dict(
        conc_ns="2",
        conc_trials=1,
        conc_ctx=8192,
        conc_tokens=512,
        smoke=False,
        prompt_variant=0,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


class FakeServer:
    """send() stand-in: records the order of (max_tokens, prompt) calls; a request is warm when its prompt was sent before."""

    def __init__(self, warm_works=True):
        self.seen = set()
        self.calls = []
        self.lock = threading.Lock()
        self.warm_works = warm_works

    def send(self, url, body, **kw):
        text = body["messages"][0]["content"]
        with self.lock:
            hit = text in self.seen and self.warm_works
            self.seen.add(text)
            self.calls.append((body["max_tokens"], text))
        mt = body["max_tokens"]
        return _r(
            ct=mt,
            cached=8192 if hit else 0,
            total=5.0 if mt > 1 else 0.2,
            dec=100.0,
        )


def _run(monkeypatch, tmp_path, fake, **kw):
    monkeypatch.setattr(tb, "send", fake.send)
    # the timed pass takes 5 s of wall (the fake server is instant)
    clock = iter(range(0, 1000, 5))
    monkeypatch.setattr(tb.time, "perf_counter", lambda: float(next(clock)))
    monkeypatch.setattr(
        tb, "concurrent_prompt", lambda i, t, c, v=0, run=0: f"p{i}-{run}"
    )
    monkeypatch.setattr(tb, "check_decode_len", lambda *a, **k: None)
    out = tmp_path / "o.jsonl"
    rows = []
    monkeypatch.setattr(tb, "emit", lambda o, **kw2: rows.append(kw2))
    tb.part_conc_decode(types.SimpleNamespace(url="u", model="m"), out, _args(**kw))
    return rows


def test_part_warms_every_prompt_one_token_then_times_the_concurrent_pass(
    monkeypatch, tmp_path
):
    fake = FakeServer()
    rows = _run(monkeypatch, tmp_path, fake)
    # warm prefill: n one-token requests first, then the solo reference, then the n timed requests
    assert [mt for mt, _ in fake.calls[:2]] == [1, 1]
    assert fake.calls[2][0] == 512 and fake.calls[2][1] == fake.calls[0][1]
    assert sorted(t for _, t in fake.calls[3:]) == sorted(t for _, t in fake.calls[:2])
    (row,) = rows
    assert row["part"] == "conc_decode" and row["n"] == 2
    assert row["sum_dec_tps"] == pytest.approx(200.0)
    assert row["solo_dec_tps"] == 100.0 and row["gain"] == pytest.approx(2.0)
    assert row["gain_in_range"] is True
    assert row["cached"] == [8192, 8192]


def test_part_refuses_when_the_prefill_cache_does_not_take(monkeypatch, tmp_path):
    fake = FakeServer(warm_works=False)
    with pytest.raises(tb.ConcDecodeNotWarm, match="not warm"):
        _run(monkeypatch, tmp_path, fake)


def test_conc_decode_is_a_supported_part():
    with open(tb.__file__) as fh:
        src = fh.read()
    assert '"conc_decode": part_conc_decode' in src
    json.dumps({"part": "conc_decode"})
