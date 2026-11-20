"""An A/B worker job whose cells never ran exits 3 with a FAILED line; a clean one exits 0 (the job must not look done when nothing was measured)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import abrun, cli  # noqa: E402


def run(tmp_path, monkeypatch, capsys, events):
    monkeypatch.setattr(abrun, "worker", lambda spec, emit: [emit(e) for e in events])
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"run_id": "r"}))
    ev = tmp_path / "ev.jsonl"
    rc = cli.cmd_ab_worker(types.SimpleNamespace(spec=str(spec), events=str(ev)))
    rows = [json.loads(line) for line in ev.read_text().splitlines()]
    return rc, capsys.readouterr().out, rows


def cell(cid, status, reasons=()):
    return {
        "t": "cell",
        "cell_id": cid,
        "variant": "cand.r0",
        "status": status,
        "reasons": list(reasons),
    }


def test_every_cell_not_run_fails_the_job_and_names_the_first(
    tmp_path, monkeypatch, capsys
):
    rc, out, rows = run(
        tmp_path,
        monkeypatch,
        capsys,
        [
            cell(
                "ab_identity",
                "NOT_RUN",
                ["arm session did not run: No module named 'mlx_vlm'"],
            ),
            cell("ab_kld", "NOT_RUN", ["arm session did not run"]),
        ],
    )
    assert (
        rc == 3
        and "FAILED: ab_identity cand.r0 NOT_RUN: arm session did not run: No module named 'mlx_vlm' (+1 more)"
        in out
    )
    assert rows[-1].get("complete") is True, (
        "the closing record is written first so the queue does not rerun the job"
    )


def test_an_infra_session_fails_the_job(tmp_path, monkeypatch, capsys):
    rc, out, _ = run(
        tmp_path,
        monkeypatch,
        capsys,
        [{"t": "session", "session_id": "s", "status": "INFRA"}],
    )
    assert rc == 3 and "FAILED: session s INFRA" in out


def test_a_clean_run_and_a_failing_cell_both_exit_0(tmp_path, monkeypatch, capsys):
    rc, out, _ = run(
        tmp_path,
        monkeypatch,
        capsys,
        [cell("a", "PASS"), cell("b", "FAIL", ["regression"]), cell("c", "N/A")],
    )
    assert rc == 0 and "FAILED" not in out
