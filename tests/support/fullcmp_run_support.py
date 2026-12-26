"""Shared helpers of test_fullcmp_run.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PIN = {
    "sha": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
    ).strip(),
    "version": "0.1.7.dev0",
    "python_executable": "/fake/venv/bin/python",
    "launch": {
        "harness_env": {
            "TFB_YUNSHU_BIN": "/fake/venv/bin/yunshu",
            "TFB_YUNSHU_SRC": "/fake/tree/python",
            "PYTHONPATH": "/fake/tree/python",
        }
    },
}


def row(
    engine,
    cid,
    est=2.0,
    reps=2,
    batch="B1",
    status="unverified",
    ctx=1024,
    ctx_tokens=1024,
    conc=1,
    kind="code",
    out=512,
    thinking="off",
    table="decode",
    media="none",
    turns="single",
    sampling="greedy",
    reason="ok",
):
    return {
        "batch": batch,
        "conc": conc,
        "ctx": ctx,
        "ctx_tokens": ctx_tokens,
        "engine": engine,
        "engine_version": "x",
        "est_gpu_min": est,
        "id": cid,
        "media": media,
        "model": "q27-4bit",
        "out_len": out,
        "phases": ["cold", "warm", "fu"],
        "prompt_kind": kind,
        "reason": reason,
        "reps": reps,
        "sampling": sampling,
        "status": status,
        "sweep": "core",
        "table": table,
        "thinking": thinking,
        "turns": turns,
    }
