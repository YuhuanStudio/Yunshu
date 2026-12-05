"""P3: the daily scoreboard command line, the idempotent per-day submit, the absolute-number table with its public-bar column, and the
append-only log (T0)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, daily  # noqa: E402
from yunshu_verify.store import ResultStore, runs  # noqa: E402

CLEAN = {
    "macos": "27",
    "chip": "M5 Max",
    "mem_gb": 128,
    "power": "AC",
    "thermal": "nominal",
    "load1": 1.0,
    "mlx": "0.3",
    "mlx_lm": "0.3",
    "mlx_vlm": "0.3",
}


def verdict(rid, label, model, pairs):
    return {
        "run_id": rid, "label": label, "model": model, "suite": "speed,conc", "base": {"commit": "b" * 40}, "cand": {"commit": "b" * 40},
        "overall": "PASS", "started": 1.0, "ended": 2.0,
        "stages": [{"name": "speed", "status": "PASS", "reasons": [], "numbers": {"pairs": pairs, "resident": True}}],
    }  # fmt: skip


def pair(metric, n, mde, base, cand, unit="tok/s"):
    return {"metric": metric, "n_pairs": n, "verdict": "ok", "delta_pct": 0.0, "ci_pct": [-mde, mde], "mde_pct": mde, "tol_pct": 2.0, "base_median": base, "cand_median": cand, "unit": unit}  # fmt: skip


def test_command_is_an_idle_priority_aa_run_of_main_with_every_cell_size():
    cmd = daily.argv("27b", "20261125")
    assert cmd[cmd.index("--priority") + 1] == "-1"
    assert cmd[cmd.index("--base") + 1] == cmd[cmd.index("--cand") + 1] == "main"
    assert cmd[cmd.index("--ctx") + 1] == "1024,8192,32768,131072"
    assert cmd[cmd.index("--conc-streams") + 1] == "1,8"
    assert cmd[cmd.index("--label") + 1] == "daily-20261125-27b"
    name, stages = ab.parse_suite(cmd[cmd.index("--suite") + 1])
    assert stages == ["speed", "conc"]


def test_run_submits_only_models_without_a_record_for_the_day(tmp_path):
    (tmp_path / "ab" / "daily-20261125-27b-abc").mkdir(parents=True)
    (tmp_path / "ab" / "daily-20261125-27b-abc" / "verdict.json").write_text(
        json.dumps({"overall": "PASS"})
    )
    got = daily.run(tmp_path, "20261125", dry=True)
    assert "27b: skipped, already measured" in got[0] and "fn: would run" in got[1]
    (tmp_path / "ab" / "daily-20261125-27b-abc" / "verdict.json").write_text(
        json.dumps({"overall": "INFRA_ERROR"})
    )
    assert (
        "27b: would run" in daily.run(tmp_path, "20261125", dry=True)[0]
    )  # an infrastructure failure reruns


def test_table_gives_absolute_numbers_pairs_and_the_bar_with_reasons(tmp_path):
    st = ResultStore(tmp_path)
    runs.ingest_ab(
        st.db,
        verdict("r1", "daily-20261125-27b-x", "qwen3.8-27b-oq4e-mtp", [pair("decode:prose", 20, 1.0, 78.0, 80.0), pair("ttft_cold@128k", 4, 1.2, 190000.0, 192000.0, "ms")]),
        env=CLEAN, env_source="live",
    )  # fmt: skip
    st.db.commit()
    rs = daily.rows(tmp_path, "20261125")
    by = {r["metric"]: r for r in rs}
    assert (
        by["decode:prose"]["absolute"] == 79.0 and by["decode:prose"]["problems"] == []
    )
    assert "fewer than 10 pairs" in by["ttft_cold@128k"]["problems"]
    assert [r["metric"] for r in rs] == ["decode:prose", "ttft_cold@128k"]
    text = daily.render(rs, "20261125")
    assert (
        "| qwen3.8-27b-oq4e-mtp | decode:prose | 79 tok/s | 20 | 1.0 | ok | yes |"
        in text
    )
    assert "no: fewer than 10 pairs" in text and "mlx_vlm 0.3" in text


def test_append_is_once_and_never_rewrites(tmp_path):
    log = tmp_path / "PERF_TREND.md"
    log.write_text("# log\n\nold entry\n")
    text = "## 2026-11-25 Daily scoreboard (x)\n\n| a |\n"
    assert daily.append(log, text, "20261125") is True
    assert daily.append(log, text, "20261125") is False
    body = log.read_text()
    assert (
        body.startswith("# log\n\nold entry\n")
        and body.count("2026-11-25 Daily scoreboard") == 1
    )


def test_the_command_parses_with_the_real_ab_parser(monkeypatch):
    from yunshu_verify import cli

    got = []
    monkeypatch.setattr(cli, "cmd_ab", lambda a: got.append(a) or 0)
    assert cli.main(daily.argv("fn", "20261125")[3:]) == 0
    a = got[0]
    assert (
        a.priority == -1
        and a.detach
        and a.allow_underpowered
        and a.ctx == daily.RUN["ctx"]
        and a.conc_streams == "1,8"
    )


def _run_dir(root, day, key, state=None, verdict_overall=None, name="abc"):
    d = root / "ab" / f"daily-{day}-{key}-{name}"
    d.mkdir(parents=True)
    (d / "ab.log").write_text("x")
    if state is not None:
        (d / "state.json").write_text(json.dumps(state))
    if verdict_overall:
        (d / "verdict.json").write_text(json.dumps({"overall": verdict_overall}))
    return d


def test_a_live_run_blocks_resubmission_even_from_an_earlier_day(tmp_path):
    # a p-1 run can wait in the gpuq queue for a day: tomorrow's tick must not stack a second one
    _run_dir(tmp_path, "20261124", "27b", state={"pid": os.getpid()})
    ok, why = daily.verdict_for(tmp_path, "20261125", "27b")
    assert not ok and "already running" in why
    assert daily.verdict_for(tmp_path, "20261125", "fn")[0]


def test_a_dead_run_is_resubmitted_a_bounded_number_of_times(tmp_path):
    # a reboot kills the detached process: the next tick resumes it (same label and commit, same directory)
    dead = os.getpid() + 7_000_000
    _run_dir(tmp_path, "20261125", "27b", state={"pid": dead}, name="a1")
    ok, why = daily.verdict_for(tmp_path, "20261125", "27b")
    assert ok and "resumes" in why
    _run_dir(tmp_path, "20261125", "27b", verdict_overall="INFRA_ERROR", name="a2")
    ok, why = daily.verdict_for(tmp_path, "20261125", "27b")
    assert not ok and "a person looks" in why


def test_a_run_dir_without_state_is_running_only_while_fresh(tmp_path):
    d = _run_dir(tmp_path, "20261125", "fn")
    assert daily.run_state(d, d.stat().st_mtime + 5) == "running"
    assert daily.run_state(d, d.stat().st_mtime + 2 * daily.FRESH_S + 3600) == "dead"


def test_run_takes_a_lock_and_writes_the_table_of_a_settled_day(tmp_path, monkeypatch):
    st = ResultStore(tmp_path)
    runs.ingest_ab(
        st.db,
        verdict("r1", "daily-20261124-27b-x", "qwen3.8-27b-oq4e-mtp", [pair("decode:prose", 20, 1.0, 78.0, 80.0)]),
        env=CLEAN, env_source="live",
    )  # fmt: skip
    st.db.commit()
    _run_dir(tmp_path, "20261124", "27b", verdict_overall="PASS", name="x")
    for key in daily.MODELS:  # both models are blocked today so nothing is submitted
        _run_dir(tmp_path, "20261125", key, state={"pid": os.getpid()}, name="live")
    monkeypatch.setattr(
        daily.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("submitted")),
    )
    out = daily.run(tmp_path, "20261125")
    assert any("table written" in o for o in out)
    assert "| decode:prose |" in (tmp_path / "daily" / "20261124.md").read_text()
    # written once
    assert not any("table written" in o for o in daily.run(tmp_path, "20261125"))


def test_the_launchd_agent_renders_and_runs_the_idempotent_command():
    import subprocess

    root = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        [str(root / "scripts/dev/verify-daily-install")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert (
        "com.yunshu.verify-daily" in out
        and "yunshu_verify.daily" in out
        and "<integer>3600</integer>" in out
    )
    assert "@REPO@" not in out and "(dry run" in out


def test_upstream_look_runs_refsync_then_vendor_check_once_a_week(
    tmp_path, monkeypatch
):
    calls = []

    class R:
        # vendor-check exits 1 when upstream moved: a report, not a failure
        returncode = 1
        stdout = "behind: omlx 3 commits"
        stderr = ""

    monkeypatch.setattr(
        daily.subprocess, "run", lambda cmd, **k: calls.append(cmd) or R()
    )
    now = 1_000_000.0
    assert daily.run_upstream(tmp_path, "20261125", dry=True, now=now) == [
        "upstream: would run refsync, vendor-check"
    ]
    out = daily.run_upstream(tmp_path, "20261125", now=now)
    assert [c[-1].rsplit("/", 1)[-1] for c in calls] == [
        "refsync.sh",
        "check_upstream.py",
    ]
    assert out == ["upstream refsync: exit 1", "upstream vendor-check: exit 1"]
    assert (
        "behind: omlx 3 commits"
        in (tmp_path / "daily" / "upstream-20261125.md").read_text()
    )
    assert daily.run_upstream(tmp_path, "20261126", now=now + 6 * 86400) == [
        "upstream: checked within the last 7 days"
    ]
    assert len(calls) == 2
    daily.run_upstream(tmp_path, "20261202", now=now + 8 * 86400)
    assert len(calls) == 4


def test_only_the_scheduled_tick_does_the_upstream_look(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        daily, "run_upstream", lambda *a, **k: seen.append(1) or ["upstream: x"]
    )
    for key in daily.MODELS:
        _run_dir(tmp_path, "20261125", key, state={"pid": os.getpid()}, name="live")
    daily.run(tmp_path, "20261125")
    assert not seen
    assert "upstream: x" in daily.run(tmp_path, "20261125", upstream=True)
