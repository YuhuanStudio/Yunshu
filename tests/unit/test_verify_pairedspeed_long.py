"""Long-context paired speed: heartbeats, token-sized timeouts, budget guard, partial rows (PM-SPEED-LONG-INFRA)."""

import time

from yunshu_verify import pairedspeed as ps


def test_heartbeat_emits_while_a_request_is_in_flight():
    got = []
    ps.set_heartbeat(got.append)
    try:
        with ps.beating("req", every=0.02):
            time.sleep(0.2)
    finally:
        ps.set_heartbeat(None)
    assert len(got) >= 3 and all(e["t"] == "hb" and e["what"] == "req" for e in got)
    n = len(got)
    time.sleep(0.1)
    assert len(got) == n, "no beat after the request ended"


def test_no_heartbeat_without_an_emitter():
    with ps.beating("x", every=0.01):
        time.sleep(0.05)


def test_timeout_scales_with_tokens():
    assert ps.request_timeout_s(1024) < 330
    assert (
        ps.request_timeout_s(131072) > 1500
    )  # a 189 s 128K prefill is far inside it, a hang is not


def test_long_workloads_decide_early_and_cap_low():
    ws = ps.default_workloads([131072])
    cold = next(w for w in ws if w.kind == "ttft_cold")
    assert cold.max_pairs == ps.LONG_MAX_PAIRS
    assert ps.min_n(cold) == ps.LONG_MIN_PAIRS < ps.MIN_PAIRS
    short = ps.Workload("ttft_cold", 1024, 12)
    assert ps.min_n(short) == ps.MIN_PAIRS


def test_plan_long_sizes_budget_from_prefill_and_is_empty_for_short():
    assert ps.plan_long([1024, 8192], True) == {}
    p = ps.plan_long([131072], False)
    assert (
        p["chunk"] == ps.LONG_CHUNK and p["budget_s"] > 3 * 4 * 189
    )  # many 189 s prefills fit


class _Arm:
    def __init__(self, ms, clock, dt):
        self.ms, self.clock, self.dt = ms, clock, dt

    def sample(self, w, nonce):
        self.clock[0] += self.dt
        return {
            "ttft_ms": self.ms,
            "decode_tps": 1.0,
            "cached": 0,
            "wall_ms": self.ms,
            "prompt_tokens": 10,
        }


def test_budget_guard_does_not_start_a_round_that_cannot_finish():
    clock = [0.0]
    arms = {
        "base": _Arm(100.0, clock, 100.0),
        "cand": _Arm(100.0, clock, 100.0),
    }  # a round costs 200 s
    w = ps.Workload("ttft_cold", 131072, 5)
    run, rows = ps.run_pairs(arms, [w], budget_s=500.0, clock=lambda: clock[0])
    assert clock[0] <= 500.0, "never runs past the budget"
    assert rows[0]["n_pairs"] == 2 and rows[0]["verdict"] == "inconclusive"


def test_rows_from_events_are_partial_and_inconclusive():
    w = ps.Workload("ttft_cold", 131072, 5)
    ev = [{"t": "hb"}] + [
        {"t": "pair", "workload": w.name, "base": 100.0, "cand": 99.0} for _ in range(2)
    ]
    rows, lines = ps.rows_from_events(ev, [w])
    assert (
        rows[0]["partial"]
        and rows[0]["verdict"] == "inconclusive"
        and "partial, 2 pairs" in lines[0]
    )
    assert ps.rows_from_events([{"t": "hb"}], [w]) == ([], [])


def test_partial_rows_never_keep_a_deciding_verdict():
    """Enough pairs that summarize() alone would decide (a clear 20 % regression): a worker killed before its result row must still read INCONCLUSIVE."""
    w = ps.Workload("ttft_cold", 131072, 5)
    ev = [
        {"t": "pair", "workload": w.name, "base": 100.0 + i, "cand": 120.0 + i}
        for i in range(12)
    ]
    decided = ps.summarize(
        w, [e["base"] for e in ev], [e["cand"] for e in ev], ps.TOL_PCT, 1, [0] * 12
    )
    assert decided["verdict"] in ("ok", "improvement", "regression"), (
        "the fixture must be decidable"
    )
    rows, _ = ps.rows_from_events(ev, [w])
    assert rows[0]["verdict"] == "inconclusive" and rows[0]["partial"]


def test_decided_long_workload_stops_at_the_long_floor():
    clock = [0.0]
    arms = {"base": _Arm(100.0, clock, 1.0), "cand": _Arm(100.0, clock, 1.0)}
    w = ps.Workload("ttft_cold", 131072, 5)
    run, rows = ps.run_pairs(arms, [w], budget_s=1e9, clock=lambda: clock[0])
    assert rows[0]["n_pairs"] <= 5 and rows[0]["verdict"] in ("ok", "inconclusive")


def test_ttft_cell_estimate_scales_with_the_sizes():
    assert ps.ttft_cell_est_s([1024]) < 100
    assert (
        ps.ttft_cell_est_s([32768, 131072]) > 1500
    )  # the fixed 600 s of the cell spec was below one 128K run


def test_ab_job_timeout_sees_the_ttft_sizes():
    from types import SimpleNamespace

    from yunshu_verify.abrun import Runner as ABRun

    cell = SimpleNamespace(
        est_s=600, params={"mode": "ttft", "tokens": [32768, 131072], "max_reps": 5}
    )
    stub = SimpleNamespace(cells={"c": cell})
    assert ABRun.cell_est_s(stub, "c", {}) > 1500
    assert ABRun.cell_est_s(stub, "c", {"c": {"tokens": [1024]}}) == 600
    assert (
        ABRun.cell_est_s(
            SimpleNamespace(
                cells={"d": SimpleNamespace(est_s=77, params={"mode": "decode"})}
            ),
            "d",
            {},
        )
        == 77
    )


def test_long_workload_stops_at_its_cap_not_at_the_next_check():
    clock = [0.0]
    n = [0]

    class Wild(_Arm):
        def sample(self, w, nonce):
            n[0] += 1
            self.ms = 100.0 + 200.0 * (
                n[0] % 3 == 0
            )  # a wide interval: never decided early
            return super().sample(w, nonce)

    arms = {"base": _Arm(100.0, clock, 1.0), "cand": Wild(100.0, clock, 1.0)}
    w = ps.Workload("ttft_cold", 131072, 5)
    _run, rows = ps.run_pairs(arms, [w], budget_s=1e9, clock=lambda: clock[0])
    assert rows[0]["n_pairs"] == 5, "the pilot ran 8 pairs against a cap of 5"


def test_request_timeout_never_outlives_the_job_deadline(monkeypatch):
    """M27-2: a 128K request timeout (1.8e3 s) longer than the job timeout (1.68e3 s) was killed by gpuq mid-recv with no record."""
    import pytest

    assert ps.capped_timeout(1800.0) == 1800.0, "no deadline set: unchanged"
    now = [1000.0]
    monkeypatch.setattr(ps.time, "monotonic", lambda: now[0])
    ps.set_deadline(1680.0)
    try:
        assert ps.capped_timeout(1800.0) == pytest.approx(1680.0 - ps.DEADLINE_MARGIN_S)
        now[0] += 1600.0
        assert ps.capped_timeout(1800.0) < 40.0
        now[0] += 100.0
        with pytest.raises(ps.DeadlineExceeded):
            ps.capped_timeout(1800.0)
        assert ps.deadline_hit()
    finally:
        ps.set_deadline(None)


def test_ask_converts_a_timeout_at_the_deadline_into_deadline_exceeded(monkeypatch):
    import pytest

    class Client:
        def post(self, *a, timeout, **k):
            assert timeout <= 100.0
            raise TimeoutError("read timed out")

    ps.set_deadline(100.0 + ps.DEADLINE_MARGIN_S)
    real = ps.time.monotonic
    monkeypatch.setattr(
        ps.time, "monotonic", lambda: real() + 10_000
    )  # the clock passes the deadline during the request
    try:
        monkeypatch.setattr(ps, "capped_timeout", lambda t: min(t, 100.0))
        with pytest.raises(ps.DeadlineExceeded):
            ps.ask(Client(), "m", "hi", 1)
    finally:
        ps.set_deadline(None)


def test_speed_pairs_worker_exits_3_on_deadline_without_a_complete_record(
    tmp_path, monkeypatch, capsys
):
    import json
    import types

    from yunshu_verify import cli

    def boom(spec, emit):
        emit({"t": "pair", "workload": "w", "block": 0})
        raise ps.DeadlineExceeded("late")

    monkeypatch.setattr(ps, "worker", boom)
    spec, ev = tmp_path / "s.json", tmp_path / "e.jsonl"
    spec.write_text(json.dumps({"run_id": "r"}))
    rc = cli.cmd_speed_pairs_worker(
        types.SimpleNamespace(spec=str(spec), events=str(ev))
    )
    rows = [json.loads(x) for x in ev.read_text().splitlines()]
    assert rc == 3 and "FAILED: deadline" in capsys.readouterr().out
    assert rows[-1]["t"] == "deadline" and not any(r.get("complete") for r in rows)


def _step_series(n, step_at, before, after, jitter):
    return [
        (before if i < step_at else after) + jitter[i % len(jitter)] for i in range(n)
    ]


def test_a_step_both_arms_took_is_decided_by_the_flat_pair_ratio_not_a_candidate_regression():
    """aap13-27b (A/A, same commit on both arms): ttft_warm@1k stepped 15 -> 19.5 ms at the same repeat in both arms; only the candidate's
    growth crossed the 25 % line (26 %), so the cell was FAIL. The ratio cand/base is flat: the machine moved, not the candidate. It was voided
    (INCONCLUSIVE); a ratio that does not move is now decided by the pairs, which is what the interval measures."""
    w = ps.Workload("ttft_warm", 1024, 80)
    n = 48
    base = _step_series(
        n, 26, 15.5, 19.2, [0.0, 0.3, -0.3, 0.5, -0.5, 0.2]
    )  # growth about 24 %
    cand = _step_series(
        n, 24, 15.2, 19.5, [0.2, -0.2, 0.4, -0.4, 0.1, -0.1]
    )  # growth about 27 %
    assert ps.drift_of(base) is None and ps.drift_of(cand) is not None, (
        "the fixture reproduces the one-arm detection"
    )
    row = ps.summarize(w, base, cand)
    assert row["verdict"] == "ok" and not row["drift"] and row["common_mode_drift"]
    assert ps.overall([row])[0] == "PASS"


def test_a_candidate_only_drift_still_fails():
    w = ps.Workload("ttft_warm", 1024, 80)
    n = 48
    base = [15.5 + (0.3, -0.3, 0.2)[i % 3] for i in range(n)]
    cand = _step_series(n, 24, 15.5, 20.5, [0.2, -0.2, 0.4, -0.4])
    row = ps.summarize(w, base, cand)
    assert set(row["drift"]) == {"cand"}
    assert ps.overall([row])[0] == "FAIL"


def test_five_long_pairs_decide_with_a_finite_interval():
    """fv2-aa-gm-1201: ttft_cold@32k stopped at its 5-pair cap with CI [None, None] and MDE None: the order-statistic interval of 5 values is unbounded, so a long cell could never decide
    (A/A INCONCLUSIVE by construction). 3 to 5 pairs now take a t interval, as a few arm swaps already did."""
    w = ps.Workload("ttft_cold", 32768, 5)
    base = [10000.0, 10010.0, 9995.0, 10005.0, 10002.0]
    cand = [x * (1 + d) for x, d in zip(base, (0.0004, -0.0003, 0.0002, 0.0001, -0.0002), strict=True)]
    row = ps.summarize(w, base, cand)
    assert row["ci_pct"][0] is not None and row["ci_pct"][1] is not None and abs(row["ci_pct"][1]) < 1.0
    assert row["verdict"] == "ok", row


def test_a_warm_cache_both_alternating_arms_missed_is_not_applicable_and_the_candidate_alone_a_lost_cache():
    """An alternating-arm run (a model too large to hold twice) restarts each arm per chunk: a warm prompt both arms fail to find is the machine (listed N/A), not an INCONCLUSIVE cell."""
    class Arm:
        def __init__(self, miss):
            self.miss = miss

        def enter(self):
            pass

        def sample(self, w, nonce):
            if self.miss:
                raise ps.CacheMiss(f"{w.name}: a warm prompt reported cached_tokens=0")
            return {"ttft_ms": 10.0, "decode_tps": 50.0, "wall_ms": 11.0, "completion_tokens": 1, "prompt_tokens": 100, "cached": 5}

    for base_miss, cand_miss, key in ((True, True, "na"), (False, True, "cache_lost"), (True, False, "na")):
        run = ps.Run()
        w = ps.Workload("ttft_warm", 32768, 5)
        run.pairs[w.name] = {"base": [], "cand": []}
        live = [w]
        ps.run_chunk({"base": Arm(base_miss), "cand": Arm(cand_miss)}, live, run, 0, 1, lambda e: None)
        assert not live and w.name in run.failed and w.name in getattr(run, key), (base_miss, cand_miss, run.failed)
