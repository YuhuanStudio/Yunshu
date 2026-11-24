"""Shared helpers of test_fullcmp_e2e.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]

SCRIPTS = harness_path()

sys.path.insert(0, str(SCRIPTS))

sys.path.insert(0, str(ROOT / "scripts" / "dev"))

import fullcmp_run as fr  # noqa: E402

FAKE_JOB_ID = "2026-110301-01-fullcmp-SMOKE"


def _run_audit(root, manifest, work):
    mpath = work / "audit-manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return subprocess.run(
        [
            fr.HARNESS_PY,
            str(SCRIPTS / "fullcmp_audit.py"),
            "--root",
            str(root),
            "--manifest",
            str(mpath),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(ROOT),
    )
