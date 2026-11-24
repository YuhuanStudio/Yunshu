"""P3: the daily scoreboard command line, the idempotent per-day submit, the absolute-number table with its public-bar column, and the
append-only log (T0)."""

from __future__ import annotations

import json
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
    assert "27b: already measured" in got[0] and "fn: would run" in got[1]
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
