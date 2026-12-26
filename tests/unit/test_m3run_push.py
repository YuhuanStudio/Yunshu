"""m3run pushes: concurrent runs of one worktree never collide on a ref lock and a contended lock is waited out (bounded)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUSH = ROOT / "scripts/dev/m3run_push.sh"


def git(*a, cwd, env=None):
    return subprocess.run(
        ["git", *a], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


def make(tmp_path):
    src, remote = tmp_path / "src", tmp_path / "remote.git"
    src.mkdir()
    git("init", "-q", cwd=src)
    (src / "f").write_text("x")
    git("add", "f", cwd=src)
    message = tmp_path / "commit-message"
    message.write_text(
        "Fixture commit\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>\n"
    )
    git(
        "commit",
        "-q",
        "-F",
        str(message),
        cwd=src,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Fixture",
            "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
            "GIT_COMMITTER_NAME": "Fixture",
            "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
        },
    )
    git("init", "-q", "--bare", str(remote), cwd=tmp_path)
    return src, remote, git("rev-parse", "HEAD", cwd=src)


def run(script, env=None):
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", **(env or {})},
    )


def test_m3run_uses_one_ref_per_job_and_deletes_only_its_own():
    s = (ROOT / "scripts/dev/m3run").read_text()
    assert 'ref="refs/m5/$name-$job"' in s and "update-ref -d refs/m5/$(q1" not in s
    assert "m3_push" in s


def test_five_concurrent_pushes_all_succeed_with_distinct_refs(tmp_path):
    src, remote, sha = make(tmp_path)
    script = f". {PUSH}; for i in 1 2 3 4 5; do (m3_push {src} {sha} refs/m5/wt-$i {remote} || echo FAIL) & done; wait"
    r = run(script)
    assert "FAIL" not in r.stdout + r.stderr
    assert len(git("for-each-ref", "refs/m5", cwd=remote).splitlines()) == 5


def test_a_contended_lock_is_retried_then_succeeds_and_a_real_error_is_not(tmp_path):
    fake = tmp_path / "fakegit"
    cnt = tmp_path / "n"
    fake.write_text(
        f'#!/bin/bash\nn=$(cat {cnt} 2>/dev/null || echo 0); echo $((n+1)) > {cnt}\n[ $n -lt 2 ] && {{ echo "error: cannot lock ref x" >&2; exit 1; }}\nexit 0\n'
    )
    fake.chmod(0o755)
    env = {"GIT_BIN": str(fake), "M3_PUSH_SLEEP": "0"}
    assert run(f". {PUSH}; m3_push . abc refs/m5/a remote", env).returncode == 0
    assert cnt.read_text().strip() == "3"
    bad = tmp_path / "badgit"
    bad.write_text('#!/bin/bash\necho "fatal: no route to host" >&2\nexit 128\n')
    bad.chmod(0o755)
    assert (
        run(
            f". {PUSH}; m3_push . abc refs/m5/a remote",
            {"GIT_BIN": str(bad), "M3_PUSH_SLEEP": "0"},
        ).returncode
        == 1
    )
    always = tmp_path / "always"
    always.write_text('#!/bin/bash\necho "error: cannot lock ref" >&2\nexit 1\n')
    always.chmod(0o755)
    r = run(
        f". {PUSH}; m3_push . abc refs/m5/a remote",
        {"GIT_BIN": str(always), "M3_PUSH_SLEEP": "0", "M3_PUSH_TRIES": "3"},
    )
    assert r.returncode == 1 and "still locked after 3" in r.stderr
