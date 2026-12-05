"""A perf A/B names the candidate path it measures (engagement.py): refused at submit when it does not, derived from the changed files
when they name one speculative mode, always checked by smoke before any timing stage."""

from __future__ import annotations

import types

from yunshu_verify import cli_ab, engagement, impact


def _a(**kw):
    d = dict(
        suite="speed",
        base="main",
        cand="line-x",
        base_env=[],
        cand_env=[],
        engaged=[],
        engaged_na=None,
    )
    d.update(kw)
    return types.SimpleNamespace(**d)


def _differ(monkeypatch, paths):
    monkeypatch.setattr(cli_ab, "_is_aa", lambda a: False)
    monkeypatch.setattr(impact, "changed_paths", lambda base, cand: paths)


def test_derive_names_a_mode_only_when_the_changed_files_name_exactly_one():
    assert engagement.derive(["python/yunshu_engine/round_driver/dflash_row.py"]) == [
        "spec:dflash"
    ]
    assert engagement.derive(
        ["python/yunshu_engine/round_driver/mtp_head.py", "docs/x.md"]
    ) == ["spec:mtp"]
    assert (
        engagement.derive(
            [
                "python/yunshu_engine/round_driver/dflash_row.py",
                "python/yunshu_engine/round_driver/mtp_head.py",
            ]
        )
        == []
    )
    assert (
        engagement.derive(
            ["python/yunshu_engine/kernels/gdn_prefill.py", "tests/unit/test_dflash.py"]
        )
        == []
    )
    assert engagement.derive(None) == []


def test_a_perf_suite_without_an_engagement_is_refused_before_anything_is_queued(
    monkeypatch, capsys
):
    _differ(monkeypatch, ["python/yunshu_engine/kernels/gdn_prefill.py"])
    rc = cli_ab._engagement_gate(_a())
    err = capsys.readouterr().err
    assert rc == 2 and "feature not engaged" in err and "--engaged-na" in err


def test_a_suite_without_a_timing_stage_needs_no_engagement(monkeypatch):
    _differ(monkeypatch, ["python/yunshu_engine/kernels/gdn_prefill.py"])
    assert cli_ab._engagement_gate(_a(suite="identity,apc")) is None


def test_engaged_or_a_stated_reason_or_an_aa_passes(monkeypatch):
    _differ(monkeypatch, ["python/yunshu_engine/kernels/gdn_prefill.py"])
    a = _a(engaged=["log:DFlash2 drafts"])
    # smoke checks it, so it is in the suite
    assert cli_ab._engagement_gate(a) is None and a.suite == "smoke,speed"
    assert cli_ab._engagement_gate(_a(engaged_na="a kernel on every path")) is None
    # a blank reason is not a reason
    assert cli_ab._engagement_gate(_a(engaged_na="  ")) == 2
    monkeypatch.setattr(cli_ab, "_is_aa", lambda a: True)
    assert cli_ab._engagement_gate(_a()) is None  # an A/A measures the tool


def test_a_dflash_only_change_derives_spec_dflash_and_adds_smoke(monkeypatch):
    _differ(
        monkeypatch, ["python/yunshu_engine/round_driver/dflash_row.py", "CHANGELOG.md"]
    )
    a = _a(suite="long-speed")
    assert cli_ab._engagement_gate(a) is None
    assert a.engaged == ["spec:dflash"] and a.suite.split(",") == [
        "smoke",
        "speed_long",
    ]


def test_engaged_stage_needs_its_stage_in_the_suite_and_log_regexes(
    monkeypatch, capsys
):
    """W-GENBATCH: a multi-row feature (stacked layers) prints only when two rows run together, so smoke's single-row round-0 log can never prove it."""
    _differ(monkeypatch, ["python/yunshu_engine/round_driver/generic.py"])
    assert (
        cli_ab._engagement_gate(
            _a(suite="smoke,speed", engaged=["log:stacked"], engaged_stage="conc")
        )
        == 2
    )
    assert "not in the suite" in capsys.readouterr().err
    assert (
        cli_ab._engagement_gate(
            _a(suite="conc", engaged=["spec:mtp"], engaged_stage="conc")
        )
        == 2
    )
    assert "log:REGEX" in capsys.readouterr().err
    assert (
        cli_ab._engagement_gate(_a(suite="conc", engaged=[], engaged_stage="conc")) == 2
    )
    a = _a(suite="conc", engaged=["log:stacked"], engaged_stage="conc")
    # no smoke is added: the stage's own log is the evidence
    assert cli_ab._engagement_gate(a) is None and a.suite == "conc"
