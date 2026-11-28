"""The release-gate checks that moved to `yunshu-verify gate` (parity.toml command rows): each judge fails closed.

Fakes only: no gpuq, no GPU, no model. A check function (gate_checks.sdk / cancel / long / family) counts as migrated when
(a) the stage that runs it is the `yunshu-verify gate --stages <stage>` command named in its parity row, and (b) the stage
judge fails on a bad row. The tests below assert both, with a negative control for each rule.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import coverage as cov  # noqa: E402
from yunshu_verify import gate  # noqa: E402
from yunshu_verify.gpuq import InfraError  # noqa: E402

GATE_SH = ROOT / "scripts/release/gate.sh"

# the eleven legacy rows of the release gate and the stage each one runs in
GATE_ROWS = {
    "gate.sdk": "serve-27b",
    "gate.cancel": "serve-27b",
    "gate.long": "serve-27b",
    "gate.family": "families",
    "gate.stage.install": "install",
    "gate.stage.serve-27b": "serve-27b",
    "gate.stage.families": "families",
    "gate.stage.soak-mmlu": "soak-mmlu",
    "gate.stage.soak-realistic": "soak-realistic",
    "gate.stage.agent-sessions": "agent-sessions",
    "gate.stage.long": "long",
    "gate.stage.blocks": "blocks",
}


# -- stage judge: the rows a stage writes -----------------------------------------------------------------------------------
def _rows(*pairs, **extra):
    return [dict({"check": c, "status": s}, **extra) for c, s in pairs]


@pytest.mark.parametrize(
    "bad_status", ["FAIL", "SKIP", "CONTENDED", "NOT_RUN", "ERROR"]
)
def test_stage_fails_on_any_non_pass_row(bad_status):
    rows = _rows(
        ("serve-27b.sdk.chat", "PASS"), ("serve-27b.cancel_then_next", bad_status)
    )
    ok, why = gate.judge_rows(rows, "serve-27b.")
    assert not ok and any("serve-27b.cancel_then_next" in w for w in why)


def test_negative_control_all_pass_rows_pass():
    rows = _rows(("serve-27b.sdk.chat", "PASS"), ("serve-27b.cancel_then_next", "PASS"))
    assert gate.judge_rows(rows, "serve-27b.") == (True, [])


def test_optional_skip_passes_but_a_plain_skip_does_not():
    rows = _rows(("families.qwen35.chat", "PASS"))
    rows.append({"check": "families.imagegen", "status": "SKIP", "optional": True})
    assert gate.judge_rows(rows, "families.")[0]
    rows.append({"check": "families.tts", "status": "SKIP"})
    assert not gate.judge_rows(rows, "families.")[0]


def test_only_optional_skips_is_not_a_pass():
    ok, why = gate.judge_rows(
        [{"check": "service.launchd", "status": "SKIP", "optional": True}], "service."
    )
    assert not ok and "no PASS rows" in why


def test_missing_rows_fail_closed():
    ok, why = gate.judge_rows([], "soak.mmlu")
    assert not ok and "did not run to completion" in why[0]
    # rows of another stage do not satisfy this stage
    ok, _ = gate.judge_rows(_rows(("install.build", "PASS")), "soak.mmlu")
    assert not ok


def test_a_crashed_client_fails_its_stage():
    # gate.sh `client()` records `<prefix>client FAIL` when the python client dies before its rows are written
    rows = _rows(("serve-27b.sdk.chat", "PASS"), ("serve-27b.client", "FAIL"))
    ok, why = gate.judge_rows(rows, "serve-27b.")
    assert not ok and any("serve-27b.client" in w for w in why)


def test_a_failed_check_function_row_fails_the_family_stage():
    rows = _rows(
        ("families.qwen35-0.8b.boot", "PASS"), ("families.qwen35-0.8b.tools", "FAIL")
    )
    ok, why = gate.judge_rows(rows, "families.")
    assert not ok and any("families.qwen35-0.8b.tools" in w for w in why)


def test_soak_prefix_does_not_judge_the_realistic_rows():
    rows = _rows(("soak.mmlu", "PASS"), ("soak.realistic", "FAIL"))
    assert gate.judge_rows(rows, "soak.mmlu")[0]
    assert not gate.judge_rows(rows, "soak.realistic")[0]


# -- stage judge: the long suite (its verdict.json) --------------------------------------------------------------------------
STAGES = ["identity", "apc", "conc", "longqa"]


def _verdict(**over):
    v = {
        "overall": "PASS",
        "exit_code": 0,
        "stages": [{"name": n, "status": "PASS"} for n in STAGES],
    }
    v.update(over)
    return v


def test_long_negative_control_passes_when_everything_passed():
    assert gate.judge_long(_verdict(), STAGES) == (True, [])


def test_long_missing_verdict_fails():
    ok, why = gate.judge_long(None, STAGES)
    assert not ok and "no verdict.json" in why[0]


def test_long_missing_planned_stage_fails():
    v = _verdict(stages=[{"name": n, "status": "PASS"} for n in STAGES[:-1]])
    ok, why = gate.judge_long(v, STAGES)
    assert not ok and any("longqa: missing" in w for w in why)


def test_long_not_run_stage_fails():
    v = _verdict(
        stages=[{"name": "longqa", "status": "NOT_RUN"}]
        + [{"name": n, "status": "PASS"} for n in STAGES[:-1]]
    )
    ok, why = gate.judge_long(v, STAGES)
    assert not ok and any("longqa: NOT_RUN" in w for w in why)


@pytest.mark.parametrize(
    "over",
    [
        {"overall": "FAIL", "exit_code": 1},
        {"overall": "INCONCLUSIVE", "exit_code": 3},
        {"overall": "PASS", "exit_code": 2},
        {"overall": "INFRA_ERROR", "exit_code": 2, "infra_error": "gpuq job lost"},
    ],
)
def test_long_non_pass_verdict_fails(over):
    ok, why = gate.judge_long(_verdict(**over), STAGES)
    assert not ok and why


# -- evidence fingerprint: a reuse only for the same evidence ----------------------------------------------------------------
@pytest.fixture
def fake_repo(monkeypatch):
    """git diff and the checkpoint identity are faked: the fingerprint depends on them and nothing else here."""
    state = {"diff": "", "ident": {}}
    monkeypatch.setattr(gate, "git", lambda *a, **k: state["diff"])
    monkeypatch.setattr(
        gate, "checkpoint_identity", lambda p: state["ident"].get(str(p), "ident-0")
    )
    return state


def test_fingerprint_changes_with_a_job_env_value(fake_repo):
    base = gate.stage_fingerprint("families", {"FAMILIES": "a"}, "c0", Path("."))
    assert (
        gate.stage_fingerprint("families", {"FAMILIES": "a"}, "c0", Path(".")) == base
    )
    assert (
        gate.stage_fingerprint("families", {"FAMILIES": "b"}, "c0", Path(".")) != base
    )


def test_fingerprint_changes_with_the_checkpoint_identity(fake_repo):
    env = {"M_FLASHNEXT": "/models/flashnext"}
    base = gate.stage_fingerprint("families", env, "c0", Path("."))
    fake_repo["ident"]["/models/flashnext"] = (
        "ident-changed"  # same path, other weights
    )
    assert gate.stage_fingerprint("families", env, "c0", Path(".")) != base


def test_fingerprint_changes_with_an_uncommitted_edit_and_the_commit(fake_repo):
    base = gate.stage_fingerprint("install", {}, "c0", Path("."))
    fake_repo["diff"] = "+ an edit\n"
    edited = gate.stage_fingerprint("install", {}, "c0", Path("."))
    assert edited != base
    assert gate.stage_fingerprint("install", {}, "c1", Path(".")) not in (base, edited)


def test_fingerprint_changes_with_the_long_reference(fake_repo):
    a = gate.stage_fingerprint("long", {}, "c0", Path("."), "v0.1.0@aaa")
    b = gate.stage_fingerprint("long", {}, "c0", Path("."), "v0.1.1@bbb")
    assert a != b


# -- the command rows: each gate check lives in the stage that the parity row names ------------------------------------------
def _gate_parity():
    return {
        r.legacy: r
        for r in cov.load_parity()
        if r.legacy in GATE_ROWS or r.legacy.startswith("gate.")
    }


def test_every_gate_row_is_a_command_row_for_its_stage():
    rows = _gate_parity()
    assert set(rows) == set(GATE_ROWS)
    for legacy, stage in GATE_ROWS.items():
        row = rows[legacy]
        assert row.grade == "command", legacy
        assert row.refs == (f"yunshu-verify gate --stages {stage}",), legacy
        assert stage in gate.GATE_STAGES, legacy


def test_negative_control_an_unknown_stage_is_refused_before_any_job(tmp_path):
    # the command must fail closed on a stage name it does not know (no queue, no git call is reached)
    with pytest.raises(InfraError, match="unknown gate stage"):
        gate.run_gate(["serve-27B"], gq=SimpleNamespace(), repo=tmp_path)


def _section_of(text: str, call: str) -> str | None:
    """The gate.sh stage (its section header's stage name) that contains `call`."""
    section = None
    found = None
    for line in text.splitlines():
        m = re.match(r"# ── \d+b?\. ([\w-]+)", line)
        if m:
            section = m.group(1)
        if call in line:
            found = section
    return found


def test_gate_sh_runs_each_check_function_in_the_stage_named_by_its_row():
    text = GATE_SH.read_text()
    expect = {
        "client serve-27b. sdk": "serve-27b",
        "client serve-27b. cancel": "serve-27b",
        "client serve-27b. long": "serve-27b",
        "client families.$label. family": "families",
    }
    for call, stage in expect.items():
        assert _section_of(text, call) == stage, call


def test_negative_control_a_check_moved_out_of_its_stage_is_seen():
    moved = "# ── 1. install: x\n# ── 2. serve-27b: y\nclient serve-27b. sdk --url $URL\n# ── 3. families: z\nclient families.$label. family\n"
    assert _section_of(moved, "client serve-27b. sdk") == "serve-27b"
    assert _section_of(moved, "client families.$label. family") == "families"
    wrong = moved.replace("client serve-27b. sdk --url $URL\n", "")
    assert _section_of(wrong, "client serve-27b. sdk") is None
