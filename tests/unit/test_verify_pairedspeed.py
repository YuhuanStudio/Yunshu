"""Paired speed statistics and the sampling loop, against scripted samplers (no server)."""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import pairedspeed as ps  # noqa: E402

DEC = ps.Workload("decode", 0, 60)
WARM = ps.Workload("ttft_warm", 70, 60)


def noisy(rng, mean, sd, shift=0.0):
    return [mean * (1 + shift) * (1 + rng.gauss(0, sd)) for _ in range(40)]


def test_identical_arms_are_ok_with_a_narrow_interval():
    rng = random.Random(3)
    b, c = noisy(rng, 80.0, 0.01), noisy(rng, 80.0, 0.01)
    row = ps.summarize(DEC, b, c)
    assert (
        row["verdict"] == "ok" and abs(row["delta_pct"]) < 1.0 and row["mde_pct"] < 1.0
    )


def test_a_decode_slowdown_beyond_tolerance_is_a_regression():
    rng = random.Random(4)
    b, c = (
        noisy(rng, 80.0, 0.01),
        noisy(rng, 80.0, 0.01, shift=-0.06),
    )  # 6 % fewer tokens per second
    row = ps.summarize(DEC, b, c)
    assert row["verdict"] == "regression" and row["worse_pct"] > 4


def test_a_ttft_increase_is_a_regression_and_a_decrease_an_improvement():
    rng = random.Random(5)
    base = noisy(rng, 40.0, 0.01)
    assert (
        ps.summarize(WARM, base, noisy(rng, 40.0, 0.01, shift=0.08))["verdict"]
        == "regression"
    )
    assert (
        ps.summarize(WARM, base, noisy(rng, 40.0, 0.01, shift=-0.08))["verdict"]
        == "improvement"
    )


def test_a_change_under_the_timer_granularity_is_never_a_regression():
    base = [10.0 + 0.001 * i for i in range(30)]
    cand = [x + 0.3 for x in base]  # 3 % but 0.3 ms
    assert ps.summarize(WARM, base, cand)["verdict"] == "ok"


def test_too_few_pairs_is_inconclusive():
    assert ps.summarize(DEC, [80.0] * 5, [60.0] * 5)["verdict"] == "inconclusive"


def test_a_noisy_straddle_is_inconclusive_not_ok():
    rng = random.Random(6)
    row = ps.summarize(DEC, noisy(rng, 80.0, 0.12), noisy(rng, 80.0, 0.12, shift=-0.02))
    assert row["verdict"] == "inconclusive" and row["mde_pct"] > 2


def test_bootstrap_is_deterministic():
    xs = [1.0, 2.0, 3.0, 4.0, 10.0, 2.5, 3.5]
    assert ps.bootstrap_ci(xs) == ps.bootstrap_ci(xs)


class Scripted:
    """An arm whose samples are drawn from a distribution; counts its requests."""

    def __init__(self, rng, tps=80.0, ttft=40.0, sd=0.01):
        self.rng, self.tps, self.ttft, self.sd, self.calls, self.entered = (
            rng,
            tps,
            ttft,
            sd,
            0,
            0,
        )

    def enter(self):
        self.entered += 1

    def sample(self, w, nonce):
        self.calls += 1
        z = 1 + self.rng.gauss(0, self.sd)
        return {
            "decode_tps": self.tps * z,
            "ttft_ms": self.ttft * z,
            "wall_ms": 5.0 * z,
            "cached": 1,
        }


def test_the_loop_stops_each_workload_as_soon_as_the_interval_decides():
    rng = random.Random(7)
    arms = {"base": Scripted(rng), "cand": Scripted(rng)}
    run, rows = ps.run_pairs(arms, [DEC, WARM], budget_s=60)
    assert all(r["verdict"] == "ok" for r in rows)
    assert all(r["n_pairs"] < 60 for r in rows), (
        "an identical pair decides long before its cap"
    )
    assert ps.overall(rows)[0] == "PASS"
    assert all("client_wall_delta_pct" in r for r in rows)


def test_a_real_regression_fails_the_overall_verdict():
    rng = random.Random(8)
    arms = {"base": Scripted(rng), "cand": Scripted(rng, tps=72.0, ttft=44.0)}
    _, rows = ps.run_pairs(arms, [DEC, WARM], budget_s=60)
    verdict, why = ps.overall(rows)
    assert verdict == "FAIL" and len(why) == 2


def test_the_pair_cap_ends_an_undecidable_workload_inconclusive():
    rng = random.Random(9)
    capped = ps.Workload("decode", 0, 16)
    arms = {"base": Scripted(rng, sd=0.15), "cand": Scripted(rng, tps=78.4, sd=0.15)}
    _, rows = ps.run_pairs(arms, [capped], budget_s=60)
    assert rows[0]["verdict"] == "inconclusive" and rows[0]["stopped"] == "pair cap 16"


def test_the_arm_order_alternates_between_blocks():
    rng = random.Random(10)
    seen = []
    arms = {"base": Scripted(rng), "cand": Scripted(rng)}
    ps.run_pairs(
        arms,
        [DEC],
        budget_s=60,
        emit=lambda ev: seen.append(ev["order"]) if ev["t"] == "pair" else None,
    )
    assert seen[:4] == ["bc", "cb", "bc", "cb"]


def test_the_time_budget_is_a_hard_cap():
    rng = random.Random(11)
    t = iter(range(0, 10_000, 100))
    arms = {"base": Scripted(rng, sd=0.2), "cand": Scripted(rng, sd=0.2)}
    _, rows = ps.run_pairs(
        arms,
        [ps.Workload("decode", 0, 500)],
        budget_s=250,
        clock=lambda: float(next(t)),
    )
    assert rows[0]["n_pairs"] <= 3 and rows[0]["stopped"] == "time budget"


def test_chunked_mode_enters_one_arm_at_a_time_and_pairs_by_block():
    rng = random.Random(12)
    arms = {"base": Scripted(rng), "cand": Scripted(rng)}
    _, rows = ps.run_pairs(arms, [DEC], budget_s=60, chunk=6)
    assert rows[0]["verdict"] == "ok" and rows[0]["n_pairs"] >= ps.MIN_GROUPS
    assert arms["base"].entered == arms["cand"].entered > 0


def test_a_missing_engine_header_makes_that_workload_invalid_not_the_run():
    class NoHeader(Scripted):
        def sample(self, w, nonce):
            if w.kind == "decode":
                return {
                    "decode_tps": None,
                    "ttft_ms": None,
                    "wall_ms": 1.0,
                    "cached": 1,
                }
            return super().sample(w, nonce)

    rng = random.Random(13)
    _, rows = ps.run_pairs(
        {"base": NoHeader(rng), "cand": NoHeader(rng)}, [DEC, WARM], budget_s=60
    )
    by = {r["metric"]: r for r in rows}
    assert (
        by["decode"]["verdict"] == "invalid"
        and "X-Yunshu-Decode-Tps" in by["decode"]["why"]
    )
    assert by[WARM.name]["verdict"] == "ok"
    verdict, why = ps.overall(rows)
    assert verdict == "INCONCLUSIVE" and "not measurable" in why[0]


def test_chunk_mode_counts_arm_swaps_not_requests():
    d = [1.0, 1.1, 0.9, 1.0, 1.2, 1.1, 0.8, 1.0] * 3
    assert ps.grouped(d, 6) == [
        statistics_median(d[i : i + 6]) for i in range(0, 18, 6)
    ] + ([statistics_median(d[18:24])] if len(d) >= 24 else [])
    row = ps.summarize(DEC, [80.0] * 12, [80.0] * 12, group=6)
    assert row["n_pairs"] == 2 and row["verdict"] == "inconclusive", (
        "two swaps are too few to decide"
    )


def statistics_median(xs):
    import statistics

    return statistics.median(xs)


def test_default_workloads_name_each_metric_once():
    names = [w.name for w in ps.default_workloads((70, 560))]
    assert (
        len(names) == len(set(names))
        and "decode:prose" in names
        and "decode:zh" in names
        and "ttft_cold@560" in names
    )


def test_agentic_workloads_exist_only_for_recorded_bodies_and_replay_cold_and_followup(
    tmp_path,
):
    (tmp_path / "cc1.json").write_text(
        json.dumps(
            {
                "model": "x",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "You are an agent."},
                    {"role": "user", "content": "Fix the bug."},
                ],
            }
        )
    )
    (tmp_path / "notes.txt").write_text("not a body")
    bodies = ps.agent_bodies(tmp_path)
    assert list(bodies) == ["cc1"]
    names = [w.name for w in ps.default_workloads((70,), bodies=bodies)]
    assert "agentic_cold:cc1" in names and "agentic_warm:cc1" in names
    assert not any(w.name.startswith("agentic") for w in ps.default_workloads((70,)))

    class Client:
        def __init__(self):
            self.sent = []

        def post(self, path, json=None, timeout=None):
            self.sent.append(json)
            cached = 0 if "[cold" in json["messages"][0]["content"] else 40
            return type(
                "R",
                (),
                {
                    "status_code": 200,
                    "text": "",
                    "headers": {
                        "x-yunshu-ttft-ms": "12.5",
                        "x-yunshu-cached-tokens": str(cached),
                        "x-yunshu-decode-tps": "50",
                    },
                    "json": lambda self: {"usage": {"completion_tokens": 1}},
                },
            )()

    c = Client()
    s = ps.Sampler.__new__(ps.Sampler)
    s.client, s.model, s.decode_tokens, s.bodies, s.warm = c, "m", 128, bodies, {}
    cold = s.sample(ps.Workload("agentic_cold", 0, 8, tag="cc1"), "abc")
    assert (
        cold["cached"] == 0
        and c.sent[-1]["messages"][0]["content"].startswith("[cold abc] ")
        and c.sent[-1]["stream"] is False
    )
    s.sample(ps.Workload("agentic_warm", 0, 30, tag="cc1"), "abc")
    assert (
        c.sent[-1]["messages"][-1]["content"] == "Continue. abc"
        and "[cold" not in c.sent[-1]["messages"][0]["content"]
    )


def test_spearman_and_drift_detection():
    assert (
        ps.spearman([1, 2, 3, 4, 5, 6]) == 1.0
        and ps.spearman([6, 5, 4, 3, 2, 1]) == -1.0
    )
    rng = random.Random(8)
    flat = [60 * (1 + rng.gauss(0, 0.05)) for _ in range(30)]
    assert ps.drift_of(flat) is None
    rising = [
        120 + 14 * i + rng.gauss(0, 8) for i in range(30)
    ]  # warm TTFT 120 -> 530 ms over 30 repeats
    f = ps.drift_of(rising)
    assert f and f["rho"] > 0.9 and f["growth_pct"] > 100


def test_drift_is_judged_per_residency_when_servers_restart():
    rng = random.Random(9)
    saw = [
        x for _ in range(6) for x in (120 + 30 * i + rng.gauss(0, 3) for i in range(6))
    ]  # six restarts, each climbing
    assert ps.drift_of(saw) is None  # whole-series view of a sawtooth is not a trend
    assert ps.drift_of(saw, group=6)["segments"] == "6/6"


def test_drift_in_both_arms_is_a_void_cell_not_a_regression_and_in_the_candidate_alone_a_fail():
    """A/A (same commit, Flash-Next warm TTFT, 11-17/11-19): both arms climbed 60 -> 270 ms per residency and the run FAILED. Both arms
    moving is the machine or the protocol; the cell is void (INCONCLUSIVE). Only a candidate that drifts alone is the change's fault."""
    rng = random.Random(10)
    b = [120 + 14 * i + rng.gauss(0, 5) for i in range(30)]
    # both climb and the candidate climbs faster: the ratio moves
    c = [x * (1 + 0.01 * i + rng.gauss(0, 0.01)) for i, x in enumerate(b)]
    row = ps.summarize(WARM, b, c)
    assert row["verdict"] == "drift" and set(row["drift"]) == {"base", "cand"}
    verdict, why = ps.overall([row])
    assert verdict == "INCONCLUSIVE" and why[0].startswith("DRIFT ")
    flat = [60 * (1 + rng.gauss(0, 0.01)) for _ in range(30)]
    row = ps.summarize(WARM, flat, [120 + 14 * i for i in range(30)])
    assert set(row["drift"]) == {"cand"}
    assert ps.overall([row])[0] == "FAIL"


def test_a_trend_both_arms_share_is_decided_by_the_pairs_not_voided():
    """A/A 11-28 (27B, resident): decode:code climbed 92 -> 106 tok/s and ttft_warm@1k 11 -> 14 ms over the repeats in BOTH arms (clocks warming
    up), the paired deltas were 0.15% / 3.0%, and the run was INCONCLUSIVE on DRIFT. A common trend cancels in a paired ratio: the cell is
    decided by the pairs (and says so), while a trend of one arm, or of both at different rates, still voids it."""
    rng = random.Random(12)
    b = [120 + 14 * i + rng.gauss(0, 3) for i in range(40)]
    c = [x * (1 + rng.gauss(0, 0.004)) for x in b]
    row = ps.summarize(ps.Workload("decode", tag="code"), b, c)
    assert row["verdict"] == "ok" and not row["drift"]
    assert (
        set(row["common_mode_drift"]["arms"]) == {"base", "cand"}
        and abs(row["common_mode_drift"]["ratio_growth_pct"]) < 1
    )
    assert ps.overall([row])[0] == "PASS"


def test_both_arms_drifting_with_a_pair_ratio_move_under_the_warm_floor_is_level_noise():
    """b42 A/A (27B ttft_warm@8k, 23 ms): both arms drifted and the pairs' ratio moved 3.5% = 0.8 ms, over the 2% tolerance but a tenth of the 8 ms
    warm floor. For a warm cell that is level noise; a candidate that drifts ALONE is still a FAIL (test_a_candidate_only_drift_still_fails)."""
    rng = random.Random(14)
    b = [12 + 0.15 * i + rng.gauss(0, 0.3) for i in range(60)]
    # ratio +5% over the series, 0.6 ms
    c = [x * (1 + 0.001 * i + rng.gauss(0, 0.005)) for i, x in enumerate(b)]
    row = ps.summarize(WARM, b, c)
    assert (
        row["verdict"] != "drift" and row["common_mode_drift"]["ratio_growth_pct"] > 2.0
    )
    cold = ps.summarize(
        ps.Workload("ttft_cold", 70, 60), [x * 8 for x in b], [x * 8 for x in c]
    )
    # the same trend on a cell with no warm floor stays a void cell
    assert cold["verdict"] == "drift"


def test_ttft_prefix_cells_get_enough_pairs_to_reach_the_tolerance():
    """b42 A/As: ttft_prefix@8k stopped at its 40-pair cap with MDE 2.8% (27B) and 4.8% (Flash-Next) against a 2% tolerance: INCONCLUSIVE by
    construction. The 2% interval needs ~80 / ~250 pairs of ~0.6 s."""
    cell = next(
        w for w in ps.default_workloads(sizes=[8192]) if w.kind == "ttft_prefix"
    )
    assert cell.max_pairs >= 240


def test_a_drifting_cell_stops_sampling_at_once():
    rng = random.Random(11)
    run = ps.Run()
    b = [120 + 14 * i + rng.gauss(0, 5) for i in range(12)]
    # the candidate climbs faster than the base
    run.pairs[WARM.name] = {
        "base": b,
        "cand": [x * (1 + 0.02 * i) for i, x in enumerate(b)],
    }
    live = ps.decide(run, [WARM], 12, 2.0)
    assert live == [] and run.stopped[WARM.name].startswith("drift")


def test_a_cell_wider_than_half_the_tolerance_keeps_sampling_until_decided():
    """27B A/A: warm TTFT stopped 'narrow enough' at 2.83 % (old width target 3 % over a 2 % tolerance) with CI [-3.2, 2.47]: undecided."""
    w = ps.Workload("ttft_warm", 560, 80)
    assert not ps.ready(w, {"mde_pct": 2.83, "verdict": "inconclusive"}, 2.0)
    assert not ps.ready(w, {"mde_pct": 1.5, "verdict": "inconclusive"}, 2.0)
    assert ps.ready(w, {"mde_pct": 0.9, "verdict": "inconclusive"}, 2.0)
    assert ps.ready(w, {"mde_pct": 9.0, "verdict": "drift"}, 2.0)


def test_a_handful_of_samples_never_yields_a_95_percent_interval_from_a_bootstrap():
    """Flash-Next A/A (swap mode, 4 arm swaps): the bootstrap of 4 group medians reported CI [2.63, 147] and FAILED an identical pair."""
    assert ps.exact_median_ci([3.0, 5.0, 9.0, 40.0]) == (-math.inf, math.inf)
    assert ps.bootstrap_ci([3.0, 5.0, 9.0, 40.0]) == (-math.inf, math.inf)
    lo, hi = ps.exact_median_ci([1.0, 2, 3, 4, 5, 6])
    assert (lo, hi) == (1.0, 6.0)
    row = ps.summarize(WARM, [100.0] * 4, [140.0, 150.0, 160.0, 170.0], group=1)
    assert row["verdict"] != "regression"


def test_a_warm_sample_is_preceded_by_an_unmeasured_repeat_so_the_replay_entry_is_fresh(
    monkeypatch,
):
    """Other workloads' prompts evict the engine's 3 exact-repeat replays; the warm TTFT then depended on how many workloads were live (a false drift)."""
    sent = []

    def fake_ask(client, model, text, max_tokens, timeout=600.0):
        sent.append(text)
        return {
            "ttft_ms": 30.0,
            "decode_tps": 0.0,
            "cached": 11968,
            "wall_ms": 31.0,
            "completion_tokens": 1,
            "prompt_tokens": 12000,
        }

    monkeypatch.setattr(ps, "ask", fake_ask)
    s = ps.Sampler.__new__(ps.Sampler)
    s.client, s.model, s.bodies, s.warm = None, "m", {}, {560: "warm prompt"}
    w = ps.Workload("ttft_warm", 560, 80)
    s.sample(w, "n1")
    assert sent == ["warm prompt", "warm prompt"]


def test_swap_mode_leaves_out_the_short_warm_ttft_cell_and_keeps_a_long_one():
    names = [w.name for w in ps.default_workloads([1024, 65536], resident=False)]
    assert "ttft_warm@1k" not in names and "ttft_cold@1k" in names
    assert any(n.startswith("ttft_warm@64k") for n in names)
    assert "ttft_warm@1k" in [w.name for w in ps.default_workloads([1024])]


def test_reversed_reload_halves_cancel_the_load_order_bias_of_an_identical_pair():
    """A/A 27B recorded pairs (aap3): decode medians sit +1 % off zero for an identical pair. Injecting that bias with opposite sign in the two
    residencies, the plain pooled median is biased by nothing but the halves' mean recovers the effect and half the difference the bias."""
    rng = random.Random(21)
    true_effect, bias = 0.0, 1.5
    h1 = [true_effect + bias + rng.gauss(0, 3) for _ in range(20)]
    h2 = [true_effect - bias + rng.gauss(0, 3) for _ in range(20)]
    est = ps.halved_estimate(h1, h2)
    assert abs(est["effect"]) < 1.0 and 0.5 < est["bias"] < 2.5
    # one residency only (today's resident run): the bias is read as the effect
    assert abs(statistics.median(h1)) > abs(est["effect"])


def flip(owner):
    owner["late"] = "base" if owner["late"] == "cand" else "cand"


class BiasedArm(Scripted):
    """The arm that loaded first runs ``bias`` slower (the process bias an A/A showed); the reload hands it to the other arm."""

    def __init__(self, rng, owner, name, bias):
        super().__init__(rng, sd=0.02)
        self.owner, self.name, self.bias = owner, name, bias

    def sample(self, w, nonce):
        got = super().sample(w, nonce)
        k = 1 + (self.bias if self.owner["late"] == self.name else 0.0)
        return {**got, "decode_tps": got["decode_tps"] / k}


def biased_pair(seed, bias=0.03):
    rng = random.Random(seed)
    owner = {"late": "cand"}
    return owner, {n: BiasedArm(rng, owner, n, bias) for n in ("base", "cand")}


def test_the_half_way_reload_tags_pairs_and_cancels_the_load_order_bias():
    owner, arms = biased_pair(31)
    events, ticks = [], iter(range(0, 100_000, 10))

    def reload():
        owner["late"] = (
            "base" if owner["late"] == "cand" else "cand"
        )  # the servers restart in reversed order

    wl = ps.Workload("decode", 0, 400)
    run, rows = ps.run_pairs(
        arms,
        [wl],
        budget_s=2000,
        tol_pct=0.5,
        emit=events.append,
        clock=lambda: float(next(ticks)),
        reload=reload,
    )
    res = [e["residency"] for e in events if e["t"] == "pair"]
    assert res[0] == 0 and res[-1] == 3 and res == sorted(res)
    row = rows[0]
    assert (
        len(row["residency_pairs"]) == 4 and min(row["residency_pairs"]) >= ps.RES_MIN
    )
    assert abs(row["delta_pct"]) < 1.0 < abs(row["bias_pct"]), row


def test_without_the_reload_the_load_order_bias_reads_as_an_effect():
    _, arms = biased_pair(31)
    ticks = iter(range(0, 100_000, 10))
    _, rows = ps.run_pairs(
        arms,
        [ps.Workload("decode", 0, 400)],
        budget_s=2000,
        tol_pct=0.5,
        clock=lambda: float(next(ticks)),
    )
    assert abs(rows[0]["delta_pct"]) > 2.0 and "residency_pairs" not in rows[0]


def test_rows_rebuilt_from_events_keep_the_residency_halves():
    owner, arms = biased_pair(32)
    events = []
    ticks = iter(range(0, 100_000, 10))
    wl = ps.Workload("decode", 0, 400)
    ps.run_pairs(
        arms,
        [wl],
        budget_s=2000,
        tol_pct=0.5,
        emit=events.append,
        clock=lambda: float(next(ticks)),
        reload=lambda: flip(owner),
    )
    rows, _ = ps.rows_from_events(events, [wl], 0.5)
    assert min(rows[0]["residency_pairs"]) >= ps.RES_MIN


def test_the_reloads_split_the_pairs_into_balanced_residencies():
    owner, arms = biased_pair(33)
    ticks = iter(range(0, 1_000_000, 1))
    wl = ps.Workload("decode", 0, 60)
    _, rows = ps.run_pairs(
        arms,
        [wl],
        budget_s=10**9,
        tol_pct=0.1,
        clock=lambda: float(next(ticks)),
        reload=lambda: flip(owner),
    )
    rp = rows[0]["residency_pairs"]
    assert len(rp) == 4 and max(rp) - min(rp) <= 2 and min(rp) >= 13, rows[0]


def test_halves_that_disagree_by_more_than_the_tolerance_are_inconclusive_not_an_effect():
    """A/A 27B (aap9): warm TTFT halves at +1 % and -19 % gave a -9 % 'improvement': two processes per arm cannot separate process variance from an effect."""
    base = [100.0] * 20
    cand = [101.0] * 10 + [81.0] * 10
    row = ps.summarize(WARM, base, cand, 2.0, residency=[0] * 10 + [1] * 10)
    assert row["verdict"] == "inconclusive" and abs(row["bias_pct"]) > 2.0


def test_four_residencies_estimate_between_process_variance_and_decide_an_identical_pair():
    """The cluster interval counts processes: residency medians at +-1.5 % (load-order bias) plus 0.4 % process noise give a PASS-able interval
    at a 2 % tolerance with between_sd reported; the two-residency path could only say inconclusive."""
    rng = random.Random(5)
    parts = [
        [
            (1.5 if r % 2 == 0 else -1.5) + rng.gauss(0, 0.4) + rng.gauss(0, 2)
            for _ in range(15)
        ]
        for r in range(4)
    ]
    est = ps.cluster_estimate(parts)
    assert abs(est["effect"]) < 1.0 and est["between_sd"] > 1.0
    lo, hi = est["ci"]
    assert hi - lo < 6.0 and lo < 0 < hi


def test_cluster_interval_is_wide_when_residencies_disagree():
    parts = [[0.0] * 6, [10.0] * 6, [0.0] * 6, [10.0] * 6]
    est = ps.cluster_estimate(parts)
    lo, hi = est["ci"]
    assert est["effect"] == 5.0 and hi - lo > 10.0


def test_split_residencies_keeps_an_even_count_and_needs_pairs_per_residency():
    r = [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3 + [4] * 1
    ix = ps.split_residencies([1.0] * 13, [1.0] * 13, r)
    assert ix is not None and len(ix) == 4
    assert ps.split_residencies([1.0] * 3, [1.0] * 3, [0, 0, 1]) is None


def test_server_reload_seconds_do_not_spend_the_sampling_budget():
    """aap10-27b: three reloads of ~100 s each ate the 780 s budget (12 pairs, MDE 2.7 %); the budget and the residency timing count sampling time only."""
    owner, arms = biased_pair(41)
    t = {"now": 0.0}

    def clock():
        t["now"] += 1.0
        return t["now"]

    def slow_reload():
        t["now"] += 500.0
        flip(owner)

    wl = ps.Workload("decode", 0, 40)
    _, rows = ps.run_pairs(
        arms, [wl], budget_s=200, tol_pct=0.1, clock=clock, reload=slow_reload
    )
    assert len(rows[0]["residency_pairs"]) == 4 and rows[0]["n_pairs"] >= 20, rows[0]


def test_four_arm_swaps_of_a_cold_cell_get_a_bounded_interval():
    """aap12-fn: ttft_cold@8k had 4 arm swaps and an unbounded order-statistic CI (INCONCLUSIVE); the swaps are clusters, a t interval bounds them."""
    wl = ps.Workload("ttft_cold", 8192, 8)
    base = [1000.0] * 24
    cand = [1000.0 + (i // 6) * 0.2 for i in range(24)]
    row = ps.summarize(wl, base, cand, 2.0, group=6)
    assert row["n_pairs"] == 4 and row["ci_pct"][0] is not None and row["mde_pct"] < 1.0
    assert row["verdict"] == "ok", row


def test_two_short_residencies_of_a_cold_cell_get_a_bounded_interval():
    """aap12-27b: ttft_cold@1k had residencies of 7 and 5 pairs and an unbounded interval (None)."""
    wl = ps.Workload("ttft_cold", 1024, 12)
    cand = [1000.0 + 0.1 * (i % 3) for i in range(12)]
    row = ps.summarize(wl, [1000.0] * 12, cand, 2.0, residency=[0] * 7 + [1] * 5)
    assert row["ci_pct"][0] is not None and row["verdict"] == "ok", row


def test_a_tiny_median_difference_with_a_wide_interval_is_inconclusive_not_ok():
    """aap12-27b ttft_warm@8k: delta +4.7 %, CI +-23 % on ~10 ms. The 0.5 ms timer floor does not make it ok; the warm cell's 8 ms noise floor does (b46:
    the whole interval is 2.5 ms), while the same width on a decode cell stays inconclusive."""
    base = [10.0] * 20
    cand = [10.0 * (1.25 if i % 2 else 0.75) for i in range(20)]
    row = ps.summarize(WARM, base, cand, 2.0)
    assert row["mde_pct"] > 2.0 and row["verdict"] == "ok", row
    wide = ps.Workload("ttft_cold", 8192)  # no warm floor
    assert ps.summarize(wide, base, cand, 2.0)["verdict"] == "inconclusive"


def test_the_floor_still_applies_when_the_whole_interval_is_below_it():
    base = [0.20] * 20
    cand = [0.21] * 20
    row = ps.summarize(WARM, base, cand, 2.0)
    assert row["verdict"] == "ok", row


def test_both_arms_of_a_residency_share_the_prompt_nonce(tmp_path, monkeypatch):
    """A per-arm random nonce made the warm / prefix prompts differ in token count between the arms, so a whole residency's medians differed by
    tail pieces (A/A ttft_prefix@8k 145 vs 195 ms): the nonce is a function of the run and the residency, never of the arm."""
    made = []

    class Srv:
        def __init__(self, *a, **k):
            self.model_id, self.effective = "m", None

        def wait_ready(self):
            return 0.0

        def client(self):
            return object()

        def stop(self):
            pass

    class Rec:
        def __init__(
            self, client, model, workloads, decode_tokens, bodies, nonce=None, **kw
        ):
            made.append(nonce)

    monkeypatch.setattr(ps, "Sampler", Rec)
    monkeypatch.setattr(ps, "agent_bodies", lambda d: {})
    monkeypatch.setattr(ps, "overall", lambda rows: ("PASS", []))

    def fake_run_pairs(arms, workloads, *, reload=None, **kw):
        reload()  # a second residency, the load order reversed
        return ps.Run(), []

    monkeypatch.setattr(ps, "run_pairs", fake_run_pairs)
    spec = {
        "model_dir": str(tmp_path), "arms": [{"name": "base", "tree": None}, {"name": "cand", "tree": None}], "workloads": [],
        "run_id": "r1", "log_dir": str(tmp_path), "resident": True,
    }  # fmt: skip
    ps.worker(spec, lambda ev: None, server_factory=Srv)
    assert (
        len(made) == 4
        and made[0] == made[1]
        and made[2] == made[3]
        and made[0] != made[2]
    )
    assert all(n and len(n) == 8 for n in made)
    assert ps.residency_nonce("r1", 1) != ps.residency_nonce("r2", 1)


def test_long_pairs_raise_the_floor_and_the_cap_of_the_long_cells_only():
    ws = ps.default_workloads([1024, 32768, 131072], long_pairs=10)
    long_ = [w for w in ws if ps.is_long(w.size)]
    short = [w for w in ws if w.kind != "decode" and not ps.is_long(w.size)]
    # a warm replay costs ~0.1 s whatever the length, so its cap is WARM_LONG_MAX_PAIRS (the floor is the bar's 10); the cold prefills and decode windows are capped at the bar
    assert long_ and all(
        w.min_pairs == 10
        and w.max_pairs
        == (ps.WARM_LONG_MAX_PAIRS if w.kind in ("ttft_warm", "ttft_prefix") else 10)
        for w in long_
    )
    assert short and all(w.min_pairs == 0 for w in short)
    # arm swaps of 2 blocks: 5 swaps = 10 pairs
    assert all(ps.min_n(w) == 10 and ps.min_n(w, 2) == 5 for w in long_)
    dev = ps.default_workloads([131072])
    assert all(
        ps.min_n(w) == ps.LONG_MIN_PAIRS
        and w.max_pairs
        == (
            ps.WARM_LONG_MAX_PAIRS
            if w.kind in ("ttft_warm", "ttft_prefix")
            else ps.LONG_MAX_PAIRS
        )
        for w in dev
        if w.size
    )
    assert (
        ps.plan_long([131072], True, 10)["budget_s"]
        > 2 * ps.plan_long([131072], True)["budget_s"] - 600
    )


def test_the_daily_command_asks_for_the_bars_pairs_on_long_cells():
    from yunshu_verify import daily

    cmd = daily.argv("27b", "20261125")
    assert cmd[cmd.index("--long-pairs") + 1] == "10"


class Missing:
    """An arm whose warm cells miss the prefix cache (cached_tokens=0)."""

    def __init__(self, rng, miss: bool):
        self.inner, self.miss = Scripted(rng), miss

    def sample(self, w, nonce):
        if self.miss and w.kind in ps.WARM_KINDS:
            raise ps.CacheMissError(
                f"{w.name}: a repeated prompt reported cached_tokens=0 (no prefix cache hit)"
            )
        return self.inner.sample(w, nonce)


def test_a_warm_cell_that_misses_the_cache_in_both_arms_is_not_applicable_and_the_other_cells_decide():
    """576 GPU-min in 3 days ended INCONCLUSIVE on this: the decode cell had decided, the warm cell was a protocol limit of the model."""
    rng = random.Random(21)
    arms = {"base": Missing(rng, True), "cand": Missing(rng, True)}
    _, rows = ps.run_pairs(arms, [DEC, WARM], budget_s=60)
    warm = next(
        r for r in rows if r["metric"].startswith("ttft") and r["verdict"] == "invalid"
    )
    assert warm.get("na") and "both arms" in warm["why"]
    assert ps.overall(rows)[0] == "PASS", ps.overall(rows)


def test_a_warm_cell_that_misses_in_the_candidate_only_is_a_regression():
    rng = random.Random(22)
    arms = {"base": Missing(rng, False), "cand": Missing(rng, True)}
    _, rows = ps.run_pairs(arms, [DEC, WARM], budget_s=60)
    verdict, why = ps.overall(rows)
    assert verdict == "FAIL" and any("lost the warm cache" in x for x in why)


def test_a_warm_cell_that_misses_in_the_base_only_is_a_note_not_a_failure():
    rng = random.Random(23)
    arms = {"base": Missing(rng, True), "cand": Missing(rng, False)}
    _, rows = ps.run_pairs(arms, [DEC, WARM], budget_s=60)
    assert ps.overall(rows)[0] == "PASS" and any(
        "only the base missed" in r.get("why", "") for r in rows
    )


def test_a_cheap_decode_cell_takes_more_pairs_per_block_beside_a_costly_long_cell():
    """12 decode cells of 3 days ended INCONCLUSIVE on the time budget with ONE pair, because a block gave every workload one pair and a cold 32K TTFT pair took minutes."""
    run = ps.Run()
    cold = ps.Workload("ttft_cold", 32768, 5)
    dec = ps.Workload("decode", 0, 60, tag="prose")
    for w, ms in ((cold, 190_000.0), (dec, 3_000.0)):
        run.pairs[w.name] = {"base": [], "cand": []}
        run.wall[w.name] = {"base": [ms] * 2, "cand": [ms] * 2}
    assert ps.reps_per_block(run, cold, [cold, dec]) == 1
    assert ps.reps_per_block(run, dec, [dec]) == 1, "alone it keeps one pair per block"
    # 190 s / 3 s = 63, capped
    assert ps.reps_per_block(run, dec, [cold, dec]) == ps.REPS_MAX
    run.pairs[dec.name]["base"] = [1.0] * 58
    assert ps.reps_per_block(run, dec, [cold, dec]) == 2, (
        "never past the cell's own pair cap"
    )
    fresh = ps.Run()
    fresh.pairs[dec.name] = {"base": [], "cand": []}
    fresh.wall[dec.name] = {"base": [], "cand": []}
    assert ps.reps_per_block(fresh, dec, [cold, dec]) == 1, (
        "no cost measured yet: one pair"
    )
