"""`yunshu-verify ab` exits 0 only on a PASS verdict. Before: an impact skip, a suite emptied by --skip-stages or a refequiv replacement, and an
all-N/A run ended with exit 0 and no verdict (ledger 11-26: `ab --suite speed` printed a gate message and exited 0)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, cli, cli_ab  # noqa: E402


def a(**kw):
    d = dict(
        suite="speed",
        quick=False,
        detach=False,
        base="HEAD",
        cand="HEAD",
        model="m",
        env=[],
        cand_env=[],
        base_env=[],
        results=None,
        label="t",
        raw_argv=[],
        no_snapshot=True,
        skip_stages=("speed",),
        reps=None,
    )
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_a_suite_emptied_by_skip_stages_is_not_exit_0(monkeypatch, capsys):
    monkeypatch.setattr(cli_ab, "_refactor_gate", lambda a: None)
    monkeypatch.setattr(cli_ab, "_prefill_proxy_gate", lambda a: None)
    monkeypatch.setattr(cli_ab.ab, "power_problems", lambda *x: [])
    rc = cli.cmd_ab(a())
    assert rc != 0 and "NO VERDICT" in capsys.readouterr().err


def test_an_impact_skip_is_not_exit_0(monkeypatch, capsys):
    monkeypatch.setattr(cli_ab, "_impact_skip", lambda a: 0)
    monkeypatch.setattr(
        cli_ab.abrun, "resolve_arm", lambda *x, **k: types.SimpleNamespace(commit="c")
    )
    monkeypatch.setattr(cli_ab.abrun, "git", lambda *x: "plain refactor\n\nlossless")
    monkeypatch.setattr(cli_ab, "_is_aa", lambda a: False)
    rc = cli_ab._refactor_gate(a(refactor=True, base="b", cand="c"))
    assert rc not in (None, 0) and "NO VERDICT" in capsys.readouterr().err


def test_only_a_pass_exits_zero():
    na = {"name": "agentic", "status": "N/A"}
    assert (
        ab.overall([na], ["agentic"]) == ("N/A", ab.EXIT["N/A"]) and ab.EXIT["N/A"] != 0
    )
    assert ab.overall([], [])[1] != 0
    assert [v for v, c in ab.EXIT.items() if c == 0] == ["PASS"]


def test_every_stage_dropped_as_underpowered_is_not_exit_0(monkeypatch, capsys):
    """The path behind the ledger repro: `--drop-underpowered` emptied the suite and `_underpowered_cells` returned 0 with no run dir."""
    from yunshu_verify import scoreboard, session

    monkeypatch.setattr(session, "catalog_entry", lambda m: {"id": "m"})
    monkeypatch.setattr(scoreboard, "load_runs", lambda *_: [])
    monkeypatch.setattr(scoreboard, "cell_mde_history", lambda runs, mid: {})
    monkeypatch.setattr(
        scoreboard, "undecidable_long_stage", lambda h, st, tol: {"m": 9.0}
    )
    ns = a(
        suite="speed_long",
        skip_stages=(),
        speed_tol=None,
        ctx=None,
        drop_underpowered=True,
        allow_underpowered=False,
    )
    rc = cli_ab._underpowered_cells(ns)
    assert rc not in (None, 0) and "NO VERDICT" in capsys.readouterr().err
