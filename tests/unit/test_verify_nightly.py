"""The nightly rotation (weekday selection, budget skip) and the nightly regression report, on a throwaway result store."""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import cli, cli_run, housekeeping, nightly  # noqa: E402
from yunshu_verify.sources.models import load_catalog  # noqa: E402
from yunshu_verify.store import ResultStore  # noqa: E402

MON, SAT = (
    datetime.date(2026, 11, 16),
    datetime.date(2026, 11, 21),
)  # 2026-11-16 is a Monday


def _ns(**kw):
    base = dict(
        budget_min=120.0,
        priority=-1,
        dry_run=True,
        models_dir=None,
        results=None,
        day="all",
        report=False,
    )
    return argparse.Namespace(**{**base, **kw})


def _add_nightly(
    store, run_id, sha, started, cells, *, model="m", tier="nightly", verdict="PASS"
):
    """One finished run of `model`: `cells` maps cell id -> status."""
    store.append(run_id, {"t": "run", "run_id": run_id, "commit_sha": sha, "branch": "main", "tier": tier,
                          "device": "m5", "started": started, "ended": started + 60, "verdict": verdict})  # fmt: skip
    for cell_id, status in cells.items():
        store.append(run_id, {"t": "cell", "run_id": run_id, "cell_id": cell_id, "session_id": f"{run_id}/{model}",
                              "model": model, "variant": "default", "status": status, "wall_s": 1.0})  # fmt: skip


def test_day_tag_and_selection_by_weekday():
    assert (
        nightly.day_tag("auto", MON) == "mon" and nightly.day_tag("auto", SAT) == "sat"
    )
    assert nightly.day_tag("all") is None and nightly.day_tag("fri") == "fri"
    with pytest.raises(ValueError):
        nightly.day_tag("someday")
    rows = [
        {"id": "a", "nightly_days": ["mon"]},
        {"id": "b", "nightly_days": ["tue"]},
        {"id": "c"},
    ]
    assert [r["id"] for r in nightly.select_models(rows, "auto", MON)] == [
        "a",
        "c",
    ]  # untagged rows run every night
    assert [r["id"] for r in nightly.select_models(rows, "tue")] == ["b", "c"]
    assert [r["id"] for r in nightly.select_models(rows, "all")] == ["a", "b", "c"]


def test_catalog_rotation_puts_the_27b_on_monday_only():
    rows = [e for e in load_catalog() if e.get("nightly") and "m5" in e["devices"]]
    assert [r["id"] for r in nightly.select_models(rows, "auto", MON)] == [
        "qwen3.8-27b-oq4e-mtp"
    ]
    assert "qwen3.8-27b-oq4e-mtp" not in [
        r["id"] for r in nightly.select_models(rows, "auto", SAT)
    ]


def test_nightly_budget_skip_queues_nothing_over_budget(monkeypatch, capsys):
    queued = []
    monkeypatch.setattr(cli_run, "cmd_gpu", lambda ns: queued.append(ns) or 0)
    assert cli.cmd_nightly(_ns(dry_run=False, budget_min=0.0, day="auto")) == 0
    assert queued == [] and "skipped (budget)" in capsys.readouterr().out
    assert cli.cmd_nightly(_ns(dry_run=False, budget_min=1000.0, day="mon")) == 0
    assert [(q.model, q.priority, q.tier) for q in queued] == [
        ("qwen3.8-27b-oq4e-mtp", -1, "nightly")
    ]


def test_every_night_fits_the_budget_and_the_27b_is_under_40_minutes(capsys):
    from yunshu_verify import session

    # the estimates are each checkpoint's load time: without the 27B copy the plan would only show fallbacks
    entry = next(e for e in load_catalog() if e["id"] == "qwen3.8-27b-oq4e-mtp")
    try:
        session.resolve_model_dir(entry, session.model_dirs(None))
    except FileNotFoundError as e:
        pytest.skip(
            f"no readable 27B checkpoint, so the nightly estimates are fallbacks: {e}"
        )
    assert cli.cmd_nightly(_ns(budget_min=120.0, day="mon")) == 0
    line = next(
        ln
        for ln in capsys.readouterr().out.splitlines()
        if ln.startswith("qwen3.8-27b-oq4e-mtp:")
    )
    assert int(line.split(":")[1].split()[0]) < 40, line
    for day in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"):
        cli.cmd_nightly(_ns(budget_min=120.0, day=day))
        out = capsys.readouterr().out
        assert "skipped (budget)" not in out, f"{day}: {out}"


def test_report_detects_a_pass_that_now_fails(tmp_path, capsys):
    store = ResultStore(tmp_path)
    _add_nightly(store, "r1", "a" * 40, 1.0, {"c1": "PASS", "c2": "PASS"})
    _add_nightly(store, "r2", "b" * 40, 2.0, {"c1": "FAIL", "c2": "PASS"})
    assert nightly.report(store) == 1
    assert "REGRESSION c1[default]: PASS -> FAIL" in capsys.readouterr().out


def test_report_counts_infra_as_a_regression(tmp_path, capsys):
    store = ResultStore(tmp_path)
    _add_nightly(store, "r1", "a" * 40, 1.0, {"c1": "PASS"})
    _add_nightly(store, "r2", "b" * 40, 2.0, {"c1": "INFRA"})
    assert nightly.report(store) == 1
    assert "PASS -> INFRA" in capsys.readouterr().out


def test_report_without_regression_exits_zero_and_names_weakened_cells(
    tmp_path, capsys
):
    store = ResultStore(tmp_path)
    _add_nightly(store, "r1", "a" * 40, 1.0, {"c1": "PASS", "c2": "PASS", "c3": "FAIL"})
    _add_nightly(
        store, "r2", "b" * 40, 2.0, {"c1": "PASS", "c2": "INCONCLUSIVE", "c3": "PASS"}
    )
    assert nightly.report(store) == 0
    out = capsys.readouterr().out
    assert (
        "0 regression(s)" in out and "weakened c2[default]: PASS -> INCONCLUSIVE" in out
    )


def test_report_ignores_other_tiers_and_unfinished_runs(tmp_path):
    store = ResultStore(tmp_path)
    _add_nightly(store, "r1", "a" * 40, 1.0, {"c1": "PASS"})
    _add_nightly(
        store, "merge", "b" * 40, 2.0, {"c1": "FAIL"}, tier="merge"
    )  # a merge-tier FAIL is not a nightly regression
    _add_nightly(
        store, "open", "c" * 40, 3.0, {"c1": "FAIL"}, verdict=None
    )  # never finished: no verdict, not compared
    assert nightly.report(store) == 0


def test_report_on_an_empty_store_is_not_run_and_fails(tmp_path, capsys):
    assert nightly.report(ResultStore(tmp_path)) == 1
    assert "NOT_RUN" in capsys.readouterr().out


@pytest.fixture(autouse=True)
def _no_real_housekeeping(monkeypatch):
    """Other tests here must not run the real tree GC; test_nightly_runs_housekeeping replaces this stub."""
    monkeypatch.setattr(
        cli_run,
        "housekeeping",
        type("HK", (), {"run": staticmethod(lambda apply, repo=None: 0)}),
    )


def test_nightly_runs_housekeeping(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli_run,
        "housekeeping",
        type(
            "HK",
            (),
            {"run": staticmethod(lambda apply, repo=None: calls.append(apply) or 0)},
        ),
    )
    monkeypatch.setattr(cli_run, "load_catalog", lambda: [])
    cli.cmd_nightly(_ns(dry_run=True))
    cli.cmd_nightly(_ns(dry_run=False))
    assert calls == [
        False,
        True,
    ]  # the tree GC and the branch sweep apply only on a real nightly


def test_housekeeping_runs_tree_gc_and_branch_sweep(monkeypatch, tmp_path):
    """Hermetic (2026-11-28 audit): it used to sync the REAL main checkout's PERF_TREND.md from the real results store."""
    from yunshu_verify import perf_trend_log

    monkeypatch.setattr(
        perf_trend_log,
        "candidates",
        lambda *a, **k: pytest.fail(
            "housekeeping read a results store from a unit test"
        ),
    )
    seen = []
    monkeypatch.setattr(
        housekeeping.subprocess,
        "run",
        lambda cmd, **kw: seen.append(cmd) or type("R", (), {"returncode": 0})(),
    )
    monkeypatch.setattr(
        housekeeping,
        "sweep_branches",
        lambda repo, apply: seen.append(("sweep", apply)) or [],
    )
    # never the real checkout or results store
    housekeeping.run(apply=True, repo=tmp_path, main_checkout=tmp_path / "main")
    assert (
        str(tmp_path / "scripts/dev/yv_tree_gc.py") in seen[0] and "--apply" in seen[0]
    )
    assert f"{_vpaths.BUILD_ROOT}/snapshots" in seen[0] and seen[1] == (
        "sweep",
        True,
    )


def _git(repo, *a):
    import subprocess

    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_branch_sweep_skips_fresh_checked_out_and_unmerged(tmp_path):
    import time

    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    (r / "f").write_text("1")
    _git(r, "add", "f")
    _git(r, "commit", "-q", "-m", "a")
    _git(r, "branch", "old-merged")
    _git(r, "branch", "in-worktree")
    _git(r, "worktree", "add", "-q", str(tmp_path / "wt"), "in-worktree")
    (r / "f").write_text("2")
    _git(r, "commit", "-qam", "b")
    _git(r, "checkout", "-q", "-b", "unmerged")
    (r / "f").write_text("3")
    _git(r, "commit", "-qam", "c")
    _git(r, "checkout", "-q", "main")
    far = time.time() + 10 * 86400
    assert housekeeping.merged_branches(r, now=far) == ["old-merged"]
    assert (
        housekeeping.merged_branches(r, now=time.time()) == []
    )  # its tip commit is minutes old: not swept yet


def _tag_checkout(tmp_path):
    """A repo the way a CI tag checkout looks: one commit, detached HEAD, no branch."""
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    (r / "f").write_text("1")
    _git(r, "add", "f")
    _git(r, "commit", "-q", "-m", "a")
    _git(r, "checkout", "-q", "--detach")
    _git(r, "branch", "-D", "main")
    return r


def test_branch_sweep_in_a_checkout_without_main_sweeps_nothing(tmp_path):
    import time

    r = _tag_checkout(tmp_path)
    assert housekeeping.merged_branches(r, now=time.time() + 10 * 86400) == []


def test_trend_baseline_without_main_is_the_checked_out_history(tmp_path):
    from yunshu_verify import trend

    r = _tag_checkout(tmp_path)
    assert trend._main_ref(r) == "HEAD"
    _git(r, "branch", "main")
    assert trend._main_ref(r) == "main"
