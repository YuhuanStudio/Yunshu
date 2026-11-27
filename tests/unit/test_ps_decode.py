"""A process with a non-UTF-8 name must not crash any ``ps`` caller (UnicodeDecodeError, 2026-11-27)."""

import os
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for sub in ("python", "scripts/dev"):
    sys.path.insert(0, str(REPO / sub))


@pytest.fixture
def bad_ps(tmp_path, monkeypatch):
    """A fake ``ps`` first on PATH: numeric-column formats get valid rows, text formats get invalid UTF-8."""
    script = tmp_path / "ps"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "a = ' '.join(sys.argv[1:]); me = os.getpid(); pp = os.getppid()\n"
        "w = sys.stdout.buffer.write\n"
        "if 'command' in a or 'args' in a:\n"
        "    w(b'  99999 /bin/bad\\xff\\xfename codex exec GPUQ_RC=/x\\n')\n"
        "    w(b'/bin/bad\\xff codex exec\\n')\n"
        "elif 'comm' in a:\n"
        "    w(b'  1 0 1 0 0.0 0:00.00 bad\\xffname\\n')\n"
        "else:\n"
        "    w(f'{me} {pp} {pp}\\n'.encode() if a.count(',') == 2 else f'{me} {pp}\\n'.encode())\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return script


def test_psrun_replaces_undecodable_bytes(bad_ps):
    from yunshu_verify.psrun import ps_run, ps_stdout

    assert "�" in ps_run(["ps", "-o", "command"]).stdout
    assert "�" in ps_stdout(["ps", "-o", "command"])


def test_gpuq_contention_and_process(bad_ps):
    import gpuq_contention as c
    import gpuq_process as p

    assert "�" in c.process_snapshot()
    c.process_args()  # raises UnicodeDecodeError before the fix
    p._tree_pgids(os.getpid())
    p._group_pids(os.getpid())


def test_preflight_research_index_sweep_gc(bad_ps):
    import gpuq_preflight as pre
    import research_index as ri
    import yv_tree_gc as gc

    assert pre.leftover_pids("/nonexistent/rc") == []
    assert any("codex" in ln for ln in ri.live_workers(Path("."), None))
    assert any("codex" in ln for ln in gc.live_process_lines())


def test_worktree_sweep_listing_and_target_tree(bad_ps):
    import worktree_sweep as ws

    from yunshu_verify import target

    ws.listing(REPO)
    target.process_tree(os.getpid())


def test_remote_worker_decodes_with_replace():
    src = (REPO / "scripts/dev/gpuq_remote_worker.py").read_text()
    assert 'errors="replace"' in src


def test_no_text_true_ps_call_left():
    import re

    bad = []
    for base in ("scripts", "python"):
        for f in (REPO / base).rglob("*.py"):
            s = f.read_text()
            for m in re.finditer(r"\[\s*\"ps\"[^\]]*\][^)]*\)", s):
                call = m.group(0)
                if "text=True" in call and 'errors="replace"' not in call:
                    bad.append(f"{f.relative_to(REPO)}: {call[:60]}")
    # single-pid lookups (-p) are exempt: their own pid cannot carry a foreign name
    bad = [b for b in bad if '"-p"' not in b]
    assert not bad, bad
