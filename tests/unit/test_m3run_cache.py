"""m3run result cache: an identical tree + command that already passed returns without queueing; failures and
no-op runs are never cached."""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"
sys.path.insert(0, str(DEV))

import m3run_cache as c  # noqa: E402

PYTEST = ["python", "-m", "pytest", "-q", "-n", "12", "tests/unit"]
PASS_TAIL = "....\n21494 passed, 3 skipped in 201.30s (0:03:21)\n"


def put(tmp_path, monkeypatch, tail, rc=0, tree="t1", argv=PYTEST, models=()):
    monkeypatch.setenv("M3RUN_CACHE_DIR", str(tmp_path / "cache"))
    tf = tmp_path / "tail"
    tf.write_text(tail)
    return c.main(
        [
            "put",
            "--tree",
            tree,
            "--models",
            *models,
            "--rc",
            str(rc),
            "--tail-file",
            str(tf),
            "--job",
            "j1",
            "--seconds",
            "210",
            "--",
            *argv,
        ]
    )


def get(monkeypatch, tmp_path, tree="t1", argv=PYTEST, models=()):
    monkeypatch.setenv("M3RUN_CACHE_DIR", str(tmp_path / "cache"))
    return c.main(["get", "--tree", tree, "--models", *models, "--", *argv])


def test_pass_is_replayed_for_the_same_tree_and_command(tmp_path, monkeypatch, capsys):
    assert get(monkeypatch, tmp_path) == 1  # miss
    put(tmp_path, monkeypatch, PASS_TAIL)
    assert get(monkeypatch, tmp_path) == 0
    out = capsys.readouterr()
    assert "CACHED PASS" in out.err and "21494 passed" in out.out


def test_any_difference_in_tree_command_or_models_misses(tmp_path, monkeypatch):
    put(tmp_path, monkeypatch, PASS_TAIL)
    assert get(monkeypatch, tmp_path, tree="t2") == 1
    assert get(monkeypatch, tmp_path, argv=PYTEST + ["-x"]) == 1
    assert get(monkeypatch, tmp_path, models=("m",)) == 1


def test_failures_and_masked_runs_are_never_cached(tmp_path, monkeypatch):
    put(tmp_path, monkeypatch, "1 failed, 20 passed in 3s\n", rc=1)
    # even a masked exit 0 with a failed count
    put(tmp_path, monkeypatch, "1 failed, 20 passed in 3s\n", rc=0)
    put(tmp_path, monkeypatch, "ERROR: file or directory not found: x\n", rc=0)
    put(tmp_path, monkeypatch, "5 passed in 3s\nSKIP BUDGET EXCEEDED\n", rc=0)
    assert get(monkeypatch, tmp_path) == 1


def test_non_pytest_commands_are_not_cached(tmp_path, monkeypatch):
    echo = ["echo", "5 passed in 1s"]
    put(tmp_path, monkeypatch, "5 passed in 1s\n", argv=echo)
    assert get(monkeypatch, tmp_path, argv=echo) == 1


def _m3run_script():
    from pathlib import Path

    return Path(__file__).resolve().parents[2] / "scripts" / "dev" / "m3run"


def _repeat_stub(tmp_path, cases):
    """A stand-in for m3run itself (M3RUN_SELF): run number n prints cases[n] = (RESULT line, exit code) and logs its argv."""
    log, state = tmp_path / "argv.log", tmp_path / "n"
    arms = "".join(
        f'{n}) echo "m3run: RESULT {line}" >&2; exit {rc} ;; '
        for n, (line, rc) in cases.items()
    )
    stub = tmp_path / "stub.sh"
    stub.write_text(
        f'#!/bin/bash\necho "$*" >> {log}\nn=$(cat {state} 2>/dev/null || echo 0); n=$((n + 1)); echo $n > {state}\n'
        f'case "$n" in {arms}*) echo "m3run: RESULT exit=0 (PASS)" >&2 ;; esac\n'
    )
    stub.chmod(0o755)
    return stub, log


def test_repeat_runs_n_real_runs_and_never_counts_a_cached_replay(tmp_path):
    """E7 (2026-11-28 audit): 'run it 6x to prove a flake gone' replayed one cached PASS six times."""
    import subprocess

    script = _m3run_script()
    stub, log = _repeat_stub(
        tmp_path, {2: ("exit=0 (PASS, cached)", 0), 3: ("exit=1 (NOT-A-PASS)", 1)}
    )
    env = {**os.environ, "M3RUN_SELF": str(stub)}
    r = subprocess.run(
        [
            str(script),
            "--repeat",
            "4",
            "--committed",
            "--",
            "python",
            "-m",
            "pytest",
            "t.py",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode != 0
    assert "REPEAT 4 runs: 2 passed, 1 failed, 1 invalid (cached)" in r.stderr, r.stderr
    calls = log.read_text().splitlines()
    assert len(calls) == 4 and all(
        c.startswith("--no-cache --committed -- python") and "--repeat" not in c
        for c in calls
    )
    clean = tmp_path / "clean"
    clean.mkdir()
    stub, _ = _repeat_stub(clean, {})
    r = subprocess.run(
        [str(script), "--repeat", "3", "--", "x"],
        capture_output=True,
        text=True,
        env={**os.environ, "M3RUN_SELF": str(stub)},
    )
    assert r.returncode == 0 and "3 passed, 0 failed, 0 invalid" in r.stderr
