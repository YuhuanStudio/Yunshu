"""Agentic benchmark: task fixtures are valid and the summary statistics are right."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "scripts" / "research" / "agentic")
)
import run_agentic  # noqa: E402
import tasks as tasklib  # noqa: E402


def test_wilson():
    lo, hi = run_agentic.wilson(5, 10)
    assert 0.23 < lo < 0.25 and 0.75 < hi < 0.77
    assert run_agentic.wilson(0, 0) == (0.0, 0.0)
    lo, hi = run_agentic.wilson(10, 10)
    assert hi == 1.0 and lo > 0.69


def test_summarize(tmp_path, capsys):
    p = tmp_path / "r.jsonl"
    row = dict(
        type="run",
        engine="e",
        agent="opencode",
        task="t",
        repeat=1,
        passed=True,
        wall_s=10.0,
        requests=3,
        prompt_tokens=1000,
        cached_tokens=600,
        completion_tokens=50,
        api_errors=0,
        malformed_tool_calls=1,
        leaked_tool_markup=0,
        server_peak_gib=20.0,
        request_log=[{"decode_tok_s": 30.0, "ttft_s": 0.5}],
    )
    p.write_text(json.dumps({"type": "meta"}) + "\n" + json.dumps(row) + "\n")
    run_agentic.cmd_summarize(type("A", (), {"files": [str(p)]}))
    out = capsys.readouterr().out
    assert "| e | opencode | 1 | 1 |" in out and "60.0%" in out


# os.path, not Path.exists(): an unreadable volume (SMB EINVAL) counts as absent instead of a collection error
_AGENTIC_PYTHON_OK = os.path.exists(tasklib.PYTHON)


@pytest.mark.skipif(
    not _AGENTIC_PYTHON_OK, reason=f"agentic pyenv missing: {tasklib.PYTHON}"
)
@pytest.mark.parametrize(
    "t",
    tasklib.custom_tasks() if _AGENTIC_PYTHON_OK else [],
    ids=lambda t: t.id,
)
def test_custom_tasks_reference_passes(tmp_path, t):
    """One test per task (they were one 78 s test: it ran longest on one xdist worker)."""
    import shutil
    import subprocess

    w = tmp_path / t.id
    t.stage(w)
    assert not t.grade(w)[0], f"{t.id}: starting repo must fail"
    ref = t.src / "reference"
    shutil.copytree(ref, w, dirs_exist_ok=True)
    if (w / "apply.py").exists():
        (w / "apply.py").unlink()
        subprocess.run([tasklib.PYTHON, str(ref / "apply.py"), str(w)], check=True)
    ok, tail = t.grade(w)
    assert ok, f"{t.id}: reference must pass\n{tail}"
