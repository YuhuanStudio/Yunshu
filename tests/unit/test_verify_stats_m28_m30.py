"""M28 magnitude floor, M29 early stop on a decisive three-valued verdict, M30 power gate (pure, no GPU)."""

from yunshu_verify import ab
from yunshu_verify import pairedspeed as ps


def test_m30_too_few_rounds_is_a_config_error_not_inconclusive():
    assert (
        ab.power_problems(3, ["speed_long"])
        and "at least 4" in ab.power_problems(3, ["speed_long"])[0]
    )
    assert ab.power_problems(4, ["speed_long"]) == []
    assert ab.power_problems(1, ["conc"]) == []  # a paired-job stage, no rounds
    assert (
        ab.power_problems(1, ["smoke", "speed"]) == []
    )  # no rounds-protocol stage selected


def test_m28_consistent_small_change_is_real_under_floor_not_a_regression():
    base = [100.0, 100.0, 100.0, 100.0, 100.0]
    cand = [
        99.0,
        99.2,
        99.1,
        99.0,
        99.3,
    ]  # about 0.9 % worse, consistent, under the 2 % tolerance
    r = ab.compare_metric("decode_tps", base, cand, higher=True, time_metric=False)
    assert r["verdict"] == "neutral" and r["real_under_floor"] is True
    big = ab.compare_metric(
        "decode_tps", base, [90.0] * 5, higher=True, time_metric=False
    )
    assert big["verdict"] == "regression" and big["real_under_floor"] is False


def _w():
    return ps.Workload(**{**ps.default_workloads([140], decode_pairs=60)[0].__dict__})


def test_m29_decisive_cells_stop_early_and_undecided_ones_keep_sampling():
    w = _w()
    n = ps.min_n(w)
    same = [100.0 + 0.01 * (i % 3) for i in range(n)]
    assert ps.decisive_early(w, same, list(same), 2.0) == "ok"
    slow = [100.0] * n
    fast_cand = [100.0 * (1 + (0.2 if w.higher_is_better else -0.2))] * n
    worse = [90.0] * n if w.higher_is_better else [110.0] * n
    assert ps.decisive_early(w, slow, worse, 2.0) == "regression"
    assert ps.decisive_early(w, slow, fast_cand, 2.0) in (
        None,
        "ok",
    )  # an improvement is not a regression
    noisy_b = [100.0] * n
    noisy_c = [100.0 + (6.0 if i % 2 else -6.0) for i in range(n)]
    assert ps.decisive_early(w, noisy_b, noisy_c, 2.0) is None
    assert (
        ps.decisive_early(w, same[:2], same[:2], 2.0) is None
    )  # below the minimum pairs


def test_m28_summarize_reports_real_under_floor():
    w = _w()
    n = ps.min_n(w) + 4
    base = [100.0 + 0.1 * (i % 2) for i in range(n)]
    cand = [b * (0.99 if w.higher_is_better else 1.01) for b in base]
    row = ps.summarize(w, base, cand, 2.0)
    assert row["verdict"] == "ok" and row["real_under_floor"] is True


def test_m30_cli_refuses_before_queueing(capsys):
    import argparse

    from yunshu_verify import cli

    a = argparse.Namespace(suite="speed_long", quick=False, reps=3, detach=False)
    assert cli.cmd_ab(a) == 2
    assert "cannot reach significance" in capsys.readouterr().err


def _under_args(**kw):
    import argparse

    base = dict(
        suite="speed",
        model="m",
        ctx=None,
        speed_tol=None,
        drop_underpowered=False,
        allow_underpowered=False,
        skip_ttft_prefill=(),
    )
    return argparse.Namespace(**(base | kw))


def _history(monkeypatch, cell="ttft_warm@1k"):
    from yunshu_verify import cli, scoreboard, session

    monkeypatch.setattr(session, "catalog_entry", lambda m: {"id": "m"})
    monkeypatch.setattr(scoreboard, "load_runs", lambda *_: [])
    monkeypatch.setattr(
        scoreboard, "cell_mde_history", lambda runs, mid: {cell: [5.0, 6.0, 7.0]}
    )
    return cli


def test_m30_refuses_a_cell_its_history_says_cannot_decide(monkeypatch, capsys):
    cli = _history(monkeypatch)
    a = _under_args()
    assert cli._underpowered_cells(a) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert cli._underpowered_cells(_under_args(allow_underpowered=True)) is None
    d = _under_args(drop_underpowered=True)
    assert cli._underpowered_cells(d) is None and d.drop_cells == ("ttft_warm@1k",)


def test_m30_ignores_a_cell_the_proxy_already_skipped(monkeypatch):
    cli = _history(monkeypatch)
    assert (
        cli._underpowered_cells(_under_args(skip_ttft_prefill=("ttft_warm",))) is None
    )


def _long_history(monkeypatch, noises):
    from yunshu_verify import cli, scoreboard, session

    monkeypatch.setattr(session, "catalog_entry", lambda m: {"id": "m"})
    monkeypatch.setattr(scoreboard, "load_runs", lambda *_: [])
    hist = {f"speed_long:{m}": v for m, v in noises.items()}
    monkeypatch.setattr(scoreboard, "cell_mde_history", lambda runs, mid: hist)
    return cli


def test_m30_learns_the_long_round_cells_from_the_stored_verdicts():
    from yunshu_verify import scoreboard

    run = {
        "model": "m",
        "started": 1,
        "stages": [
            {
                "name": "speed_long",
                "numbers": {
                    "cells": [
                        {"metric": "decode_tps_c128k", "noise_pct": 6.0, "n": 2},
                        {"metric": "ttft_cold_s@128k", "noise_pct": 0.7, "n": 2},
                    ]
                },
            }
        ],
    }
    h = scoreboard.cell_mde_history([run, run, run], "m")
    assert h["speed_long:decode_tps_c128k"] == [6.0, 6.0, 6.0]
    assert (
        scoreboard.undecidable_long_stage(h, "speed_long", 2.0) == {}
    )  # ttft_cold is decidable: the stage runs
    h.pop("speed_long:ttft_cold_s@128k")
    assert scoreboard.undecidable_long_stage(h, "speed_long", 2.0) == {
        "decode_tps_c128k": 6.0
    }
    assert scoreboard.undecidable_long_stage(h, "speed_long", 2.0, min_runs=4) == {}


def test_m30_refuses_a_long_stage_when_every_recorded_metric_is_undecidable(
    monkeypatch, capsys
):
    cli = _long_history(monkeypatch, {"decode_tps_c128k": [6.0, 7.0, 8.0]})
    a = _under_args(suite="speed_long")
    assert cli._underpowered_cells(a) == 2
    assert "speed_long:decode_tps_c128k" in capsys.readouterr().err
    d = _under_args(suite="speed_long", drop_underpowered=True)
    # the only stage was dropped: no verdict (never exit 0)
    assert cli._underpowered_cells(d) == 4
    cli2 = _long_history(
        monkeypatch,
        {"decode_tps_c128k": [6.0, 7.0, 8.0], "ttft_cold_s@128k": [0.5] * 3},
    )
    assert cli2._underpowered_cells(_under_args(suite="speed_long")) is None


def test_warm_ttft_judges_against_an_absolute_ms_floor():
    """b42 A/A: 27B warm@8k levels drift 17 -> 27 ms with the same commit on both arms (MDE 34 %): not a regression, not undecided forever."""
    w = ps.Workload("ttft_warm", 8192)
    n = ps.min_n(w) + 8
    base = [20.0 + (i % 5) for i in range(n)]
    # +-4 ms around the base level
    cand = [b + 4.0 * (1 if i % 2 else -1) for i, b in enumerate(base)]
    row = ps.summarize(w, base, cand, 2.0)
    assert row["verdict"] in ("ok", "inconclusive") and row["verdict"] != "regression"
    # 6.6 ms half-width < the floor
    assert ps.ready(
        w,
        {"mde_pct": 30.0, "base_median": 22.0, "n_pairs": n, "verdict": "inconclusive"},
        2.0,
    )
    assert not ps.ready(
        w,
        {"mde_pct": 50.0, "base_median": 22.0, "n_pairs": n, "verdict": "inconclusive"},
        2.0,
    )
    # a real 10 ms warm regression (above the floor) is still one
    slow = [b + 10.0 for b in base]
    assert ps.summarize(w, base, slow, 2.0)["verdict"] == "regression"
