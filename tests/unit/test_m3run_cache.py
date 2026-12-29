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


def _inputs(models=(), also=(), helper="models-1"):
    out = []
    for m in models:
        out += ["--model", m]
    for a in also:
        out += ["--also", a]
    return [*out, "--helper", helper]


def put(tmp_path, monkeypatch, tail, rc=0, tree="t1", argv=PYTEST, **inputs):
    monkeypatch.setenv("M3RUN_CACHE_DIR", str(tmp_path / "cache"))
    tf = tmp_path / "tail"
    tf.write_text(tail)
    return c.main(
        [
            "put",
            "--tree",
            tree,
            *_inputs(**inputs),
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


def get(monkeypatch, tmp_path, tree="t1", argv=PYTEST, **inputs):
    monkeypatch.setenv("M3RUN_CACHE_DIR", str(tmp_path / "cache"))
    return c.main(
        ["get", "--accept-cached", "--tree", tree, *_inputs(**inputs), "--", *argv]
    )


def test_pass_is_replayed_for_the_same_tree_and_command(tmp_path, monkeypatch, capsys):
    assert get(monkeypatch, tmp_path) == 1  # miss
    put(tmp_path, monkeypatch, PASS_TAIL)
    assert get(monkeypatch, tmp_path) == 0
    out = capsys.readouterr()
    assert "CACHED PASS" in out.err and "21494 passed" in out.out


def _model(root: Path, name: str, weights: bytes) -> str:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(weights)
    return f"{name}={d}"


def test_a_comparison_tree_is_part_of_the_key(tmp_path, monkeypatch):
    """R3-TOOLING T3-01: the same command against another --also-tree replayed the first one's PASS."""
    put(tmp_path, monkeypatch, PASS_TAIL, also=("BASE=aaa",))
    assert get(monkeypatch, tmp_path, also=("BASE=aaa",)) == 0
    assert get(monkeypatch, tmp_path, also=("BASE=bbb",)) == 1
    assert get(monkeypatch, tmp_path, also=("CAND=aaa",)) == 1
    assert get(monkeypatch, tmp_path) == 1


def test_model_contents_are_part_of_the_key(tmp_path, monkeypatch):
    m = _model(tmp_path / "m", "tiny", b"1111")
    put(tmp_path, monkeypatch, PASS_TAIL, models=(m,))
    assert get(monkeypatch, tmp_path, models=(m,)) == 0
    stat = (tmp_path / "m/tiny/model.safetensors").stat()
    _model(tmp_path / "m", "tiny", b"2222")  # same name, same size
    os.utime(  # and the same modification time, as rsync -a leaves it
        tmp_path / "m/tiny/model.safetensors", ns=(stat.st_atime_ns, stat.st_mtime_ns)
    )
    assert get(monkeypatch, tmp_path, models=(m,)) == 1


def test_an_input_that_cannot_be_identified_disables_the_cache(tmp_path, monkeypatch):
    gone = f"tiny={tmp_path / 'nowhere'}"
    for inputs in ({"models": (gone,)}, {"helper": ""}, {"also": ("BASE=",)}):
        put(tmp_path, monkeypatch, PASS_TAIL, **inputs)
        assert get(monkeypatch, tmp_path, **inputs) == 1, inputs


def test_other_models_on_the_helper_miss(tmp_path, monkeypatch):
    """Many unit tests read $M3_MODELS without --model: what lies there is an input too."""
    put(tmp_path, monkeypatch, PASS_TAIL, helper="models-1")
    assert get(monkeypatch, tmp_path, helper="models-2") == 1


FAKE_SSH = """#!/bin/bash
cmd="${@: -1}"
printf '%s\\n----\\n' "$cmd" >> "$FAKE_LOG"
case "$cmd" in
  *"echo \\"m3run: running"*) echo "m3run: running (job fake)"; echo RUN >> "$FAKE_RUNS"; echo "5 passed in 1.0s" ;;
  *models-fingerprint*) [ -z "$FAKE_NO_FP" ] || exit 1; echo "fp:$FAKE_MODELS" ;;
esac
exit 0
"""


def test_m3run_runs_again_for_another_comparison_tree_or_model(tmp_path):
    """The whole script against a fake helper that always passes: what counts is whether it is asked to run."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *a],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    shas = []
    for n in "AB":
        (repo / "f").write_text(n)
        git("add", "f")
        git("commit", "-q", "-m", n)
        shas.append(git("rev-parse", "HEAD"))
    (tmp_path / "ssh").write_text(FAKE_SSH)
    (tmp_path / "rsync").write_text("#!/bin/bash\nexit 0\n")
    for f in ("ssh", "rsync"):
        (tmp_path / f).chmod(0o755)
    (tmp_path / "key").write_text("k")
    model = Path(_model(tmp_path / "m", "tiny", b"1111").split("=")[1])
    runs = tmp_path / "runs"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "M3RUN_SSH": str(tmp_path / "ssh"),
        "GIT_BIN": "/usr/bin/true",
        "M3_HOST": "fake@helper",
        "M3_KEY": str(tmp_path / "key"),
        "M3_REPO": "/helper/repo",
        "M3RUN_CACHE_DIR": str(tmp_path / "cache"),
        "FAKE_LOG": str(tmp_path / "log"),
        "FAKE_RUNS": str(runs),
        "FAKE_MODELS": "one",
    }

    def run(*opts, accept_cached=True, **more):
        before = runs.read_text().count("RUN") if runs.exists() else 0
        r = subprocess.run(
            [
                str(_m3run_script()),
                "--no-lock",
                *(["--accept-cached"] if accept_cached else []),
                *opts,
                "--",
                "pytest",
                "t.py",
            ],
            cwd=repo,
            env={**env, **more},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr
        now = runs.read_text().count("RUN") if runs.exists() else 0
        assert ("(PASS, cached)" in r.stderr) == (now == before), r.stderr
        return now - before

    base = lambda sha: ("--also-tree", f"BASE={sha}")  # noqa: E731
    assert run(*base(shas[0])) == 1
    assert run(*base(shas[0])) == 0  # the same inputs: replayed
    assert run(*base(shas[1])) == 1
    with_model = ("--model", str(model))
    assert run(*with_model) == 1
    assert run(*with_model) == 0
    _model(tmp_path / "m", "tiny", b"2222")
    assert run(*with_model) == 1
    assert run() == 1
    assert run() == 0
    assert run(accept_cached=False) == 1
    assert run(accept_cached=False) == 1
    assert run(FAKE_MODELS="two") == 1
    assert run(FAKE_NO_FP="1") == 1
    assert run(FAKE_NO_FP="1") == 1


def test_any_difference_in_tree_command_or_models_misses(tmp_path, monkeypatch):
    put(tmp_path, monkeypatch, PASS_TAIL)
    assert get(monkeypatch, tmp_path, tree="t2") == 1
    assert get(monkeypatch, tmp_path, argv=PYTEST + ["-x"]) == 1
    assert get(monkeypatch, tmp_path, models=(_model(tmp_path, "m", b"1"),)) == 1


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


def test_a_new_test_file_git_does_not_know_is_refused(tmp_path):
    """R2-TRUST T12: untracked files are not shipped, so a new test file did not run and the count said nothing."""
    import subprocess

    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    (repo / "f").write_text("x")
    for a in (["init", "-q"], ["add", "f"], ["commit", "-q", "-m", "x"]):
        subprocess.run([*git, *a], cwd=repo, check=True, capture_output=True)
    env = {**os.environ, "M3RUN_SSH": "/usr/bin/false", "GIT_BIN": "/usr/bin/false"}

    def run(*opts):
        cmd = [str(_m3run_script()), "--no-lock", *opts, "--", "pytest", "tests"]
        return subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)

    refused = "tests/test_new.py"
    assert refused not in run().stderr
    (repo / refused).write_text("def test_a(): pass\n")
    for opts in ((), ("--committed",)):
        r = run(*opts)
        assert r.returncode == 2 and refused in r.stderr, r.stderr
    # a long list still gets its message: `git ... | head` under pipefail died without one (H32)
    for i in range(4000):
        (repo / "tests" / f"test_generated_file_with_a_long_name_{i:05d}.py").touch()
    r = run()
    assert r.returncode == 2 and "4001 untracked file(s)" in r.stderr, r.stderr
    assert r.stderr.count("tests/test_") <= 6
    for f in (repo / "tests").glob("test_generated_*"):
        f.unlink()
    (repo / "notes.txt").write_text("not shipped, not needed")
    (repo / refused).unlink()
    assert "notes.txt" not in run().stderr


def test_cache_replay_requires_explicit_acknowledgement(tmp_path, monkeypatch, capsys):
    put(tmp_path, monkeypatch, PASS_TAIL)
    args = ["get", "--tree", "t1", "--helper", "models-1", "--", *PYTEST]
    assert c.main(args) == 1
    assert c.main(args) == 1  # another invocation is still not an independent run
    assert "--accept-cached" in capsys.readouterr().err
    assert c.main([*args[:1], "--accept-cached", *args[1:]]) == 0
