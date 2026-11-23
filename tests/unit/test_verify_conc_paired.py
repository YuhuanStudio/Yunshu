"""The conc stage on the paired residency estimator (11-23 day gate: the rounds protocol gave +-8.6 % / +-13.9 % between identical builds).

The day-gate numbers are replayed through the old per-round judge (INCONCLUSIVE) and the new interleaved estimator on a fake whose second arm in a
block is slower (the position effect seen in the real rounds) must decide: PASS for identical arms, FAIL for a real slowdown."""

from __future__ import annotations

import random
import threading
import time

import pytest

from yunshu_verify import ab
from yunshu_verify import pairedspeed as ps

# the day gate's solo_decode_tps / conc2_per_stream_tps rounds (base, cand), verdict.json of lead-daygate2-qwen3.8-27b-oq4e-mtp
SOLO = {
    "base": [46.6192, 50.6323, 49.8648, 50.2745],
    "cand": [51.6776, 42.0959, 51.7704, 51.4613],
}


def test_the_old_rounds_judge_could_not_decide_the_day_gate_numbers():
    row = ab.compare_metric(
        "solo_decode_tps", SOLO["base"], SOLO["cand"], higher=True, time_metric=False
    )
    assert row["noise_pct"] > ab.NOISE_MAX_PCT


class PositionFake:
    """Both arms share a block clock; whichever answers second in a block decodes ``second_slow`` slower (thermal / memory state)."""

    def __init__(self, rng, shift=0.0, second_slow=0.02, sd=0.02):
        self.rng, self.shift, self.second_slow, self.sd = rng, shift, second_slow, sd
        self.slot = {"n": 0}

    def sample(self, w, nonce):
        self.slot["n"] += 1
        late = self.slot["n"] % 2 == 0
        z = 1 + self.rng.gauss(0, self.sd)
        tps = 50.0 * (1 + self.shift) * z * (1 - self.second_slow if late else 1.0)
        return {"decode_tps": tps, "ttft_ms": 1.0, "wall_ms": 1.0, "cached": 1}

    def enter(self):
        pass


def _run(shift):
    rng = random.Random(11)
    base, cand = PositionFake(rng), PositionFake(rng, shift=shift)
    cand.slot = base.slot  # one shared clock
    return ps.run_pairs(
        {"base": base, "cand": cand}, ps.conc_workloads(), tol_pct=5.0, budget_s=60
    )[1]


def test_identical_arms_pass_even_with_a_position_effect():
    rows = _run(0.0)
    assert {r["verdict"] for r in rows} == {"ok"}, rows
    assert all(r["mde_pct"] <= 5.0 for r in rows)
    assert ps.overall(rows)[0] == "PASS"


def test_a_twelve_percent_slowdown_fails():
    rows = _run(-0.12)
    assert ps.overall(rows)[0] == "FAIL", rows


def test_conc_workloads_are_one_and_two_streams_with_decode_metric():
    ws = ps.conc_workloads()
    assert [w.name for w in ws] == ["conc_decode:1", "conc_decode:2"]
    assert all(w.metric == "decode_tps" and w.higher_is_better for w in ws)
    assert all(not ps.is_long(w.size) for w in ws)


# -- the sampler: warm prompts, real overlap -------------------------------------------------------------------------------
class Resp:
    def __init__(self, tps, cached, tokens, ttft_ms=5.0):
        self.status_code = 200
        self.headers = {
            "x-yunshu-decode-tps": str(tps),
            "x-yunshu-ttft-ms": str(ttft_ms),
            "x-yunshu-cached-tokens": str(cached),
        }
        self._tokens = tokens
        self.text = ""

    def json(self):
        return {"usage": {"completion_tokens": self._tokens, "prompt_tokens": 100}}


class Client:
    def __init__(self, hold=0.05, serialize=False, cached=50):
        self.hold, self.serialize, self.cached = hold, serialize, cached
        self.lock = threading.Lock()

    def post(self, path, json, timeout):
        n, t0, ttft = json["max_tokens"], time.perf_counter(), 5.0
        if n > 1:
            if self.serialize:  # a stream queued behind the other: its first token comes after the other finished
                with self.lock:
                    ttft = (time.perf_counter() - t0) * 1000.0
                    time.sleep(self.hold)
            else:
                time.sleep(self.hold)
        return Resp(40.0, self.cached, n, ttft)


def _sampler(client, monkeypatch):
    monkeypatch.setattr(ps, "count_tokens", lambda c, m, t: len(t) // 4)
    monkeypatch.setattr(
        ps.tokensize, "fit", lambda target, count, notes: (3, 1, target)
    )
    return ps.Sampler(client, "m", ps.conc_workloads(), 16)


def test_a_conc_sample_is_the_mean_of_streams_that_ran_together(monkeypatch):
    s = _sampler(Client(), monkeypatch)
    r = s.sample(ps.conc_workloads()[1], "n")
    assert r["decode_tps"] == pytest.approx(40.0) and r["completion_tokens"] == 32


def test_streams_that_ran_one_after_the_other_are_not_a_concurrent_sample(monkeypatch):
    s = _sampler(Client(serialize=True), monkeypatch)
    with pytest.raises(RuntimeError, match="together"):
        s.sample(ps.conc_workloads()[1], "n")


def test_a_warm_prompt_that_missed_the_cache_is_refused(monkeypatch):
    s = _sampler(Client(), monkeypatch)
    s.client.cached = 0
    with pytest.raises(RuntimeError, match="cached_tokens=0"):
        s.sample(ps.conc_workloads()[0], "n")


def test_conc_prompts_ask_for_a_long_answer_and_are_the_same_text_in_both_arms(
    monkeypatch,
):
    # the first GPU run (11-23): a bare notes prompt was answered in 28 tokens, so no stream decoded a full window
    a, b = _sampler(Client(), monkeypatch), _sampler(Client(), monkeypatch)
    assert a.conc and a.conc == b.conc
    assert all(t.endswith(ps.CONC_ASK) for t in a.conc.values())


def test_conc_streams_come_from_the_option_or_the_gate_default():
    from types import SimpleNamespace

    from yunshu_verify import abrun

    assert abrun.conc_streams(SimpleNamespace()) == (1, 2)
    assert abrun.conc_streams(SimpleNamespace(conc_streams="1,2,4,8")) == (1, 2, 4, 8)
    assert [w.name for w in ps.conc_workloads(streams=(4, 8))] == [
        "conc_decode:4",
        "conc_decode:8",
    ]
    import pytest

    with pytest.raises(ValueError):
        abrun.conc_streams(SimpleNamespace(conc_streams="0,99"))
