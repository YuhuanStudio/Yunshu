"""gpuq job hygiene: catch broken jobs before they queue, size timeouts from history,
and reap what a finished job leaves behind.

Most wasted GPU time came from jobs that could never succeed (a syntax error, a
missing model path, a module not importable from the job's PYTHONPATH) but only
failed after waiting in the queue and loading a 27B model, from timeouts set below
what the same kind of job is known to take, and from servers a job started that
outlived it. Python 3.9 compatible (the daemon runs on the system interpreter).
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from gpuq_process import proc_start  # noqa: E402

from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)
from yunshu_verify.psrun import ps_run  # noqa: E402

_PY = re.compile(r"(^|/)python[\d.]*$")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# a value after a flag that names an output (may not exist yet): not an input path
_OUTPUT_FLAG = re.compile(
    r"out|log|save|dump|report|csv|jsonl|tee|cache", re.IGNORECASE
)
# These declare inputs even when their parent exists. Other missing paths are
# ambiguous: a new result file in an existing directory is a valid output.
_INPUT_FLAG = re.compile(
    r"^--(?:model|drafter|draft-model|prompts?|prompt-file|corpus|input|input-file|data|dataset|config|checkpoint|weights)$"
)
_MODEL_ROOTS = tuple(r + "/" for r in host.MODEL_ROOTS)


def _split_env(cmd: list[str]) -> tuple[dict[str, str], list[str]]:
    """Strip a leading `env A=B ...` (and bare A=B) prefix; return (assignments, rest)."""
    env: dict[str, str] = {}
    i = 0
    if cmd and os.path.basename(cmd[0]) == "env":
        i = 1
    while i < len(cmd) and _ASSIGN.match(cmd[i]):
        k, v = cmd[i].split("=", 1)
        env[k] = v
        i += 1
    return env, cmd[i:]


def _python_target(rest: list[str]) -> tuple[str | None, str | None, str | None]:
    """(interpreter, script, module) of a python invocation, else (None, None, None)."""
    if len(rest) >= 3 and os.path.basename(rest[0]) == "uv" and rest[1] == "run":
        tail = [t for t in rest[2:] if not t.startswith("-")]
        rest = tail
    if not rest or not _PY.search(rest[0]):
        return None, None, None
    py, args = rest[0], rest[1:]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-m" and i + 1 < len(args):
            return py, None, args[i + 1]
        if a == "-c":
            return py, None, None
        if a.startswith("-"):
            i += 1
            continue
        return py, a, None
    return py, None, None


def _resolve_py(py: str, cwd: str, env: dict[str, str]) -> str | None:
    if os.path.isabs(py):
        return py if os.path.exists(py) else None
    if "/" in py:
        p = os.path.join(cwd, py)
        return p if os.path.exists(p) else None
    for d in env.get("PATH", os.environ.get("PATH", "")).split(os.pathsep):
        p = os.path.join(d, py)
        if os.path.exists(p):
            return p
    return None


_CHECK = (
    "import importlib.util, sys\n"
    "kind, target = sys.argv[1], sys.argv[2]\n"
    "if kind == 'script':\n"
    "    compile(open(target, encoding='utf-8').read(), target, 'exec')\n"
    "elif importlib.util.find_spec(target.split('.')[0]) is None:\n"
    "    sys.exit('module not found: ' + target)\n"
)


def worktree_problems(path: str) -> list[str]:
    """A missing job directory (a worktree that was removed or never created) is refused at
    submit with the command that creates it, not after the queue wait (2026-10-30: a gate
    job's worktree was gone and it failed with a bare 'cwd does not exist')."""
    if os.path.isdir(path):
        return []
    return [
        f"worktree does not exist: {path} "
        f"(create it: git -C <main checkout> worktree add -b <branch> {path} main)"
    ]


def behind_main(cwd: str) -> int | None:
    """How many commits the checkout at ``cwd`` lacks from main; None when unknown."""
    try:
        out = subprocess.run(
            ["git", "-C", cwd, "rev-list", "--count", "HEAD..main"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode:
        return None
    try:
        return int(out.stdout.strip())
    except ValueError:
        return None


def run_precheck(command: str, cwd: str, timeout_s: float = 1800) -> tuple[int, str]:
    """Run a CPU-only precheck shell command in the submitter, before anything is queued.
    Returns (rc, last output lines). Inside a queued job it would wait behind the GPU
    queue and fail on a stale worktree after the wait (HARNESS_BUGS 17)."""
    try:
        done = subprocess.run(
            ["/bin/sh", "-c", command],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return 124, f"precheck timed out after {timeout_s:g} s"
    lines = (done.stdout + done.stderr).strip().splitlines()
    return done.returncode, "\n".join(lines[-40:])


NOTHING_RAN_CODES = (
    4,
    5,
)  # pytest: 4 = usage error / file not found, 5 = no tests collected


def _is_pytest(rest: list[str]) -> bool:
    if not rest:
        return False
    if os.path.basename(rest[0]) in ("pytest", "py.test"):
        return True
    return any(
        rest[i] == "-m" and rest[i + 1] == "pytest" for i in range(len(rest) - 1)
    )


def pytest_problems(rest: list[str], cwd: str) -> list[str]:
    """A direct pytest call whose test path is missing exits 4 (nothing ran) after the queue wait: refuse it at submit.
    A path is an argument ending .py, or starting with tests/ (``::node`` ids are cut). A shell string is not inspected."""
    if not _is_pytest(rest):
        return []
    problems = []
    for a in rest:
        if a.startswith("-") or not (
            a.split("::")[0].endswith(".py") or a.startswith("tests/")
        ):
            continue
        path = a.split("::")[0]
        if not os.path.exists(path if os.path.isabs(path) else os.path.join(cwd, path)):
            problems.append(
                f"pytest path does not exist (pytest would exit 4, nothing ran): {path}"
            )
    return problems


def nothing_ran(cmd: list[str], rc: int | None) -> bool:
    """pytest exit 4/5 (also inside a shell string): nothing ran, which is a failure and never a pass."""
    return rc in NOTHING_RAN_CODES and (
        _is_pytest(cmd) or any("pytest" in a for a in cmd)
    )


def preflight(
    cmd: list[str], cwd: str, env: dict[str, str], outputs: list[str] | None = None
) -> list[str]:
    """Problems that make ``cmd`` certain to fail; empty when it may run. CPU only:
    compiles the job's script with the job's interpreter (no import, no GPU)."""
    problems: list[str] = []
    if not os.path.isdir(cwd):
        return worktree_problems(cwd)
    prefix, rest = _split_env(cmd)
    if not rest:
        return ["empty command"]
    job_env = {**env, **prefix}
    declared_outputs = {
        str((Path(cwd) / Path(p).expanduser()).resolve()) for p in outputs or []
    }
    problems += pytest_problems(rest, cwd)
    for i, a in enumerate(rest):
        path = None
        if a.startswith(_MODEL_ROOTS):
            path = a
        elif i > 0 and rest[i - 1] == "--model" and ("/" in a):
            path = a if os.path.isabs(a) else os.path.join(cwd, a)
        if path and not os.path.exists(path):
            problems.append(f"model path does not exist: {a}")
        elif i > 0:
            # an absolute input path (prompt file, corpus, drafter dir) that is not there yet
            flag, value = (rest[i - 1], a)
            if a.startswith("--") and "=" in a:
                flag, _, value = a.partition("=")
            if (
                value.startswith("/")
                and not _OUTPUT_FLAG.search(flag)
                and "{" not in value
                and not os.path.exists(value)
                and str(Path(value).resolve()) not in declared_outputs
                and (_INPUT_FLAG.fullmatch(flag) or not Path(value).parent.is_dir())
            ):
                problems.append(
                    f"input path does not exist: {value}; if this is an output, "
                    "declare it with gpuq submit --out PATH -- <command>, or use "
                    "the command's --out/--output flag"
                )
    py, script, module = _python_target(rest)
    if py is None:
        exe = rest[0]
        if exe.endswith(".sh") and not os.path.exists(os.path.join(cwd, exe)):
            problems.append(f"script does not exist: {exe}")
        return problems
    interp = _resolve_py(py, cwd, job_env)
    if interp is None:
        return problems + [f"interpreter not found: {py}"]
    if script is not None:
        spath = script if os.path.isabs(script) else os.path.join(cwd, script)
        if not os.path.exists(spath):
            return problems + [f"script does not exist: {script}"]
        target, kind = spath, "script"
    elif module is not None:
        target, kind = module, "module"
    else:
        return problems
    run_env = dict(job_env)
    pp = run_env.get("PYTHONPATH")
    if pp:
        run_env["PYTHONPATH"] = os.pathsep.join(
            p if os.path.isabs(p) else os.path.join(cwd, p)
            for p in pp.split(os.pathsep)
        )
    try:
        out = subprocess.run(
            [interp, "-I" if kind == "script" else "-s", "-c", _CHECK, kind, target],
            cwd=cwd,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return problems + [f"preflight could not run {interp}: {e}"]
    if out.returncode != 0:
        lines = [ln for ln in (out.stderr or out.stdout).strip().splitlines() if ln]
        problems.append(f"{kind} {target}: " + " / ".join(lines[-3:]))
    return problems


def label_problems(label: str) -> list[str]:
    """A job label is one token: it names the job id and is typed into gpuq reprioritize/status."""
    if any(c.isspace() for c in label):
        return [
            f"label {label!r} contains whitespace; a label is one token (use '-' between words)"
        ]
    return []


_SPACED_OPTION_OR_NUMBER = re.compile(r"^[-/]|^\d+$")
_SCRIPT_FLAGS = {"-c", "-lc", "-ec", "-ic", "-xc"}
_SHELL_TOKENS = ("&&", "||", ";", "|", "\n", "$(", "`", ">")


def spaced_arg_problems(cmd: list[str], cwd: str) -> list[str]:
    """argv elements that look like several arguments glued into one. zsh does not word-split
    $VAR, so ``--engine "$ENG"`` with ENG="yunshu-tf4 1024" reaches the job as one argument.
    Flagged only when the element has whitespace AND either (a) one of its parts starts with
    ``-`` or ``/`` or is purely numeric, or (b) every part names an existing path. Anything else
    (a prompt such as "hello world", an env assignment KEY=a b) is allowed. Escape: --allow-spaced-args."""
    problems: list[str] = []
    for i, a in enumerate(cmd):
        parts = a.split()
        if len(parts) < 2 or not any(c.isspace() for c in a) or _ASSIGN.match(a):
            continue
        # a script handed to an interpreter (bash -c / -lc, python -c) or any shell command line
        if (i and cmd[i - 1] in _SCRIPT_FLAGS) or any(t in a for t in _SHELL_TOKENS):
            continue
        glued = any(_SPACED_OPTION_OR_NUMBER.search(p) for p in parts)
        paths = all(
            os.path.exists(p if os.path.isabs(p) else os.path.join(cwd, p))
            for p in parts
        )
        if glued or paths:
            problems.append(
                f"argv element {a!r} contains whitespace and looks like several arguments; "
                "zsh does not word-split $VAR; pass separate arguments or use ${=VAR} "
                "(--allow-spaced-args submits it as one argument)"
            )
    return problems


_OUT_FLAGS = ("--out", "--output", "--out-dir", "--outdir", "--log")


def ensure_out_dirs(cmd: list[str], cwd: str) -> list[str]:
    """Create the missing parent directory of every output path the job names
    (``--out F`` / ``--out=F``); a job must not fail after its queue wait because
    its results directory was never made. Returns the directories created."""
    made: list[str] = []
    for i, a in enumerate(cmd):
        path = None
        if a in _OUT_FLAGS and i + 1 < len(cmd):
            path = cmd[i + 1]
        elif a.startswith(tuple(f + "=" for f in _OUT_FLAGS)):
            path = a.split("=", 1)[1]
        if not path or path.startswith("-") or "$" in path:
            continue
        full = path if os.path.isabs(path) else os.path.join(cwd, path)
        parent = (
            full
            if a.startswith("--out-dir") or a.startswith("--outdir")
            else os.path.dirname(full)
        )
        if parent and not os.path.isdir(parent):
            with contextlib.suppress(OSError):
                os.makedirs(parent, exist_ok=True)
                made.append(parent)
    return made


# ---------------------------------------------------------------- timeouts

_NOISE = re.compile(r"^(r?\d+[a-z]?|\d{3,}[a-z0-9]*|[a-z]|[a-z]\d+|[0-9a-f]{4,})$")
# Words that say how a run went, not what it measures.
_GENERIC = frozenset(
    ["final", "pilot", "fixed", "main", "base", "cand", "new", "old", "test", "run"]
    + ["quick", "full", "retry", "again"]
)


def kind(label: str) -> frozenset[str]:
    """What a job does, without its worker prefix and run counters:
    'wide8-quality200-1' -> {'quality200'}; 'prefill6-readme-http32k-r3-0800' ->
    {'readme', 'http32k'}."""
    toks = (label or "").lower().split("-")[1:]
    return frozenset(t for t in toks if t and not _NOISE.match(t) and t not in _GENERIC)


def program(cmd: list | None) -> str | None:
    """What a job runs, from its command: the ``-m`` module (plus its subcommand word for yunshu_verify) or the script's file name; None
    when unknown. ``env K=V python -m yunshu_verify session ...`` -> 'yunshu_verify session'; ``python scripts/x/probe.py a`` -> 'probe.py'."""
    toks = [str(t) for t in cmd or []]
    for i, t in enumerate(toks):
        if t == "-m" and i + 1 < len(toks):
            nxt = toks[i + 2] if i + 2 < len(toks) else ""
            sub = (
                nxt
                if toks[i + 1] == "yunshu_verify" and not nxt.startswith("-")
                else ""
            )
            return f"{toks[i + 1]} {sub}".strip()
        if t.endswith((".py", ".sh")) and "=" not in t.split("/")[-1]:
            return os.path.basename(t)
    return None


def active_seconds(job: dict) -> float | None:
    st, en = job.get("started"), job.get("ended")
    if not st or not en:
        return None
    paused = sum((b or en) - a for a, b in job.get("pauses") or [])
    return max(0.0, en - st - paused)


def learned_timeout(
    label: str,
    requested_s: float,
    history: list[dict],
    now: float | None = None,
    cmd: list | None = None,
) -> tuple[float, str | None]:
    """Raise ``requested_s`` to 1.5x the longest active run of the same kind of job
    in the last 7 days when it is below 1.3x of it. Without a finished run a timed-out one raises it once, to twice what
    that run got; a run whose limit had been raised already does not raise it further (20 min grew to 1191 in six resubmits
    of a job that hung). A history job that runs another program than ``cmd`` is a different
    kind of work whatever its label tokens share (a 57 min verify session once raised
    every 9 min refequiv of the same model to 86 min, out of the short lane).
    Returns (timeout_s, note or None)."""
    mine = program(cmd)
    want = kind(label)
    if not want:
        return requested_s, None
    now = now or time.time()
    # A finished run says how long the kind takes; a timed-out one only bounds it
    # from below and is used when no run finished (a badly sized timed-out job
    # must not inflate every later timeout of its kind).
    best: dict[str, tuple[float, str | None]] = {
        "done": (0.0, None),
        "timeout": (0.0, None),
    }
    for j in history:
        state = j.get("state")
        if state not in best or now - (j.get("ended") or 0) > 7 * 86400:
            continue
        have = kind(j.get("label") or "")
        if not have or not (want <= have or have <= want):
            continue
        theirs = program(j.get("cmd"))
        if mine and theirs and mine != theirs:
            continue
        secs = active_seconds(j)
        if state == "timeout" and "raised from" in (j.get("timeout_note") or ""):
            continue
        if secs and secs > best[state][0]:
            best[state] = (secs, j.get("id"))
    longest, source = best["done"] if best["done"][0] else best["timeout"]
    if longest and requested_s < 1.3 * longest:
        if not best["done"][0]:
            new = max(requested_s, 2.0 * longest)
            return (
                new,
                f"raised from {requested_s / 60:g} min to {new / 60:.0f}, once: {source} timed out after {longest / 60:.1f} min",
            )
        new = float(int(1.5 * longest / 60 + 1) * 60)
        return (
            new,
            f"raised from {requested_s / 60:g} min: {source} ran {longest / 60:.1f} min",
        )
    return requested_s, None


# ---------------------------------------------------------------- leftovers


def leftover_pids(rc_path: str, exclude: set[int] | None = None) -> list[int]:
    """Processes still carrying this job's GPUQ_RC in their environment."""
    try:
        out = ps_run(["ps", "eww", "-ax", "-o", "pid=,command="], timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    needle = f"GPUQ_RC={rc_path}"
    pids = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            if needle + " " in parts[1] + " ":
                pids.append(int(parts[0]))
    skip = (exclude or set()) | {os.getpid()}
    return [p for p in pids if p not in skip]


def reap(rc_path: str, grace_s: float = 10.0) -> list[int]:
    """SIGTERM (then SIGKILL) every process left behind by a finished job."""
    pids = leftover_pids(rc_path)
    started = {p: proc_start(p) for p in pids}
    for p in pids:
        for sig in (signal.SIGCONT, signal.SIGTERM):
            with contextlib.suppress(OSError):
                os.kill(p, sig)
    end = time.time() + grace_s
    alive = pids
    while alive and time.time() < end:
        time.sleep(0.2)
        alive = [p for p in alive if _alive(p)]
    for p in alive:
        if proc_start(p) != started[p]:
            continue  # it ended meanwhile and the pid is somebody else's
        with contextlib.suppress(OSError):
            os.kill(p, signal.SIGKILL)
    return pids


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def rc_path_for(logs: Path, jid: str) -> str:
    return str(logs / f"{jid}.rc")
