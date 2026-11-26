"""Shared helpers of test_fullcmp_e2e_session.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import sys
from pathlib import Path

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = harness_path()

import json  # noqa: E402

import pytest  # noqa: E402

sys.path.insert(0, str(SCRIPTS))

sys.path.insert(0, str(ROOT / "scripts" / "dev"))

sys.path.insert(0, str(ROOT / "tests" / "support"))

import fullcmp_manifest as fm  # noqa: E402
import fullcmp_run as fr  # noqa: E402

from tests.support.fullcmp_e2e_support import _run_audit  # noqa: E402

ENGINES_UNDER_TEST = ("yunshu", "tf-1.2.1")

VARIANTS = (0, 1)


@pytest.fixture(params=ENGINES_UNDER_TEST)
def engine(request):
    return request.param


def _rows(engine, specs):
    """Runnable manifest rows: each spec at prompt variants 0 and 1, one rep, the expected count
    carried on the row (smoke-style)."""
    rows = []
    for variant in VARIANTS:
        for sp in specs:
            row = fm._cell_row(engine, fm.SMOKE_BATCH, sp)
            row["id"] = f"{row['id']}.v{variant}"
            row["reps"] = 1
            row["prompt_variant"] = variant
            row["est_gpu_min"] = 0.0
            rows.append(row)
    return rows


def _audit_clean(raw: Path, rows, plan, pin, tmp: Path):
    manifest = fr.audit_manifest(rows, [fm.SMOKE_BATCH], pin, plan.engine_order)
    manifest["stub_engine"] = True  # test only: the engine process is the session stub
    manifest["stub_engines"] = sorted({c["engine"] for c in manifest["cells"]})
    res = _run_audit(raw, manifest, tmp)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
    assert "0 violations" in res.stdout, res.stdout[-2000:]


def _records(raw: Path, engine: str, cell_id: str):
    path = raw / engine / f"{cell_id}-r0.jsonl"
    assert path.exists(), f"cell file missing: {path}"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert rows[0]["part"] == "session"
    return rows[1:]


def _decode(raw, engine, row):
    return [r for r in _records(raw, engine, row["id"]) if r.get("part") == "decode"]


def assert_unsupported_restart(tmp: Path, engine: str, spec: dict) -> None:
    """An engine registered without a disk tier (fullcmp_manifest.NO_DISK_TIER): its restart cell is the
    census's explicit 'unsupported' status. It is planned as skipped, never run, and the audit accepts it
    from the manifest's own unsupported list with no measurement (an empty results root passes)."""
    assert engine in fm.NO_DISK_TIER, engine
    status, reason = fm.cell_status(engine, spec)
    assert status == fm.UNS and "no disk tier" in reason, (status, reason)
    rows = _rows(engine, [spec])
    raw = tmp / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    fr.configure(raw, tmp / "work")
    pin = json.loads(fr.PIN_PATH.read_text())
    plan = fr.plan_batch(rows, fm.SMOKE_BATCH, pin)
    assert not plan.jobs and not plan.runnable, [j.label for j in plan.jobs]
    assert plan.skipped and all(
        "unsupported" in why and "no disk tier" in why for _r, why in plan.skipped
    ), plan.skipped
    manifest = fr.audit_manifest(rows, [fm.SMOKE_BATCH], pin, plan.engine_order)
    assert [u["engine"] for u in manifest["unsupported"]] == [engine] * len(rows)
    assert all(u["turns"] == "restart" for u in manifest["unsupported"])
    res = _run_audit(raw, manifest, tmp)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-2000:]
    assert "UNSUPPORTED" in res.stdout and "no disk tier" in res.stdout, res.stdout[
        -2000:
    ]
