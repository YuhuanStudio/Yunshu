"""``ab --device m3``: the correctness stages of an A/B on the helper Mac (tiered verification: T1 tiny-architecture checkpoints, no M5 queue wait).

Both arms run in ONE ``m3run`` job. The helper syncs one source tree per job, so ``m3run --also-tree`` puts three trees there at once: the harness
snapshot (the job's own tree: the tool that runs ``ab-worker``) and the base and candidate commits (``$M3_TREE_BASE`` / ``$M3_TREE_CAND``). The
spec's arm trees, model directory, capture and log directories are shell placeholders the worker expands on the helper (``--expand-env``); events
come back as ``VERIFY-EVENT`` lines and the capture files as ``capture_file`` events, so the orchestrator reads exactly what a queue job would have
written. Only non-timing stages of an allowlisted tiny checkpoint run there; a base capture made on the helper is never reused for the M5
(no reference cache, no base reuse on this lane).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import REPO_ROOT, m3

# correctness only: a timing, memory or device-numerics claim stays on the M5
STAGES_ON_M3 = frozenset({"smoke", "identity", "apc"})
_PLACEHOLDER = re.compile(r"\$\{(\w+)\}")


def refusal(entry: dict, stages: list[str], a, base_arm, cand_arm) -> str | None:
    """Why this A/B cannot run on the helper (a clear message at submit); None when it can."""
    if "m3" not in entry.get("devices", ()):
        return f"{entry['id']} is not on the helper allowlist (catalog devices {entry.get('devices')})"
    bad = sorted(set(stages) - STAGES_ON_M3)
    if bad:
        return f"stage(s) {', '.join(bad)} make timing, memory or device-numerics claims or need the M5: --device m3 runs only {', '.join(sorted(STAGES_ON_M3))}"
    if getattr(a, "engaged", None):
        return "--engaged checks server logs on the machine that ran them; the helper lane returns events and captures only"
    for arm in (base_arm, cand_arm):
        if getattr(arm, "python", None):
            return f"the {arm.name} arm has its own interpreter ({arm.python}): the helper lane runs the shared venv only"
        if getattr(arm, "dirty", False):
            return f"the {arm.name} arm has uncommitted changes: the helper lane ships commits"
    try:
        m3.preflight(entry, getattr(a, "models_dir", None))
    except ValueError as exc:
        return str(exc)
    return None


def remote_spec(spec: dict, entry: dict) -> dict:
    """The job spec with every machine path replaced by a placeholder the helper's worker expands: arm trees, the model directory, capture and log dirs."""
    out: dict[str, Any] = json.loads(json.dumps(spec))
    out["model_dir"] = "${M3_MODELS}/" + entry["dir"]
    out["capture_dir"] = "${TMPDIR}/ab-captures"
    out["log_dir"] = "${TMPDIR}/ab-logs"
    for arm in out["arms"]:
        arm["tree"] = (
            "${M3_TREE_BASE}"
            if arm["name"] in ("base", "basepin")
            else "${M3_TREE_CAND}"
        )
        arm["python"] = None
    return out


def expand_env(value):
    """``${VAR}`` placeholders of a spec (strings anywhere inside) expanded from the environment; an unset variable is an error, not an empty path."""
    if isinstance(value, str):

        def sub(m: re.Match) -> str:
            if m.group(1) not in os.environ:
                raise KeyError(
                    f"spec placeholder ${{{m.group(1)}}} is not set on this machine"
                )
            return os.environ[m.group(1)]

        return _PLACEHOLDER.sub(sub, value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


def capture_events(capture_dir: Path) -> list[dict]:
    """One ``capture_file`` event per file the worker left in its capture directory (digest JSON), so the orchestrator can write them back."""
    if not capture_dir.is_dir():
        return []
    return [
        {
            "t": "capture_file",
            "name": str(p.relative_to(capture_dir)),
            "text": p.read_text(encoding="utf-8"),
        }
        for p in sorted(capture_dir.rglob("*"))
        if p.is_file()
    ]


def command(
    entry: dict,
    base_commit: str,
    cand_commit: str,
    spec_dir: Path,
    spec_name: str,
    models_dir: str | None,
) -> list[str]:
    """The ``m3run`` command line: harness tree = cwd, the two arm commits as extra trees, the checkpoint and the spec directory synced as models."""
    from .session import model_dirs, resolve_model_dir

    return [
        str(REPO_ROOT / "scripts/dev/m3run"),
        "--also-tree", f"BASE={base_commit}",
        "--also-tree", f"CAND={cand_commit}",
        "--model-at", entry["dir"], str(resolve_model_dir(entry, model_dirs(models_dir))),
        "--model-at", f"ab-spec/{spec_dir.name}", str(spec_dir),
        "--",
        "python", "-m", "yunshu_verify", "ab-worker",
        "--spec-m3", f"ab-spec/{spec_dir.name}/{spec_name}",
        "--expand-env", "--stdout-events",
    ]  # fmt: skip


def parse_line(line: str) -> dict | None:
    if not line.startswith(m3.PREFIX):
        return None
    try:
        ev = json.loads(line[len(m3.PREFIX) :])
    except json.JSONDecodeError:
        return None
    return ev if isinstance(ev, dict) and "t" in ev else None


def run(
    entry: dict,
    spec: dict,
    base_commit: str,
    cand_commit: str,
    work_dir: Path,
    events_file: Path,
    capture_dir: Path,
    harness_tree: Path | None,
    models_dir: str | None,
    tag: str,
    log: Callable[[str], None] = print,
    popen=subprocess.Popen,
) -> tuple[bool, int, float]:
    """Run one job on the helper. Writes ``events_file`` (the events of the worker) and the capture files; returns (complete, rc, wall seconds).
    ``complete`` is the worker's own closing record, as for a queue job."""
    spec_dir = work_dir / f"m3spec-{tag}"
    spec_dir.mkdir(parents=True, exist_ok=True)
    (spec_dir / "spec.json").write_text(json.dumps(remote_spec(spec, entry), indent=1))
    events_file.write_text("")
    capture_dir.mkdir(parents=True, exist_ok=True)
    cmd = command(entry, base_commit, cand_commit, spec_dir, "spec.json", models_dir)
    t0 = time.time()
    proc = popen(
        cmd,
        cwd=str(harness_tree or REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    complete = False
    with events_file.open("a", encoding="utf-8") as f:
        for line in proc.stdout:
            ev = parse_line(line)
            if ev is None:
                print(line, end="", flush=True)
                continue
            if ev["t"] == "capture_file":
                dest = capture_dir / ev["name"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(ev["text"], encoding="utf-8")
                continue
            if ev["t"] == "complete":
                complete = bool(ev.get("complete"))
            f.write(json.dumps(ev, sort_keys=True, default=str) + "\n")
    rc = proc.wait()
    log(f"m3 job rc={rc} complete={complete} in {time.time() - t0:.0f}s")
    return complete, rc, time.time() - t0
