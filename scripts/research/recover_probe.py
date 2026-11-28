"""Run one RECOVER probe, fail closed.   recover_probe.py run KEY | list | backlog

``run`` executes the probe's wrapped command, streams its output, and exits nonzero unless the command exited 0,
printed something, printed no Traceback, and matched EVERY engagement regex. It prints one ``RECOVER_PROBE`` JSON
line either way. ``backlog`` prints the entries for lead/backlog_extra.json ({"key","minutes","argv"}), each argv a
`scripts/dev/gpuq run --priority -1 ...` submission that runs from the repo root.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recover_probes import KEY_RE, Probe, all_probes  # noqa: E402

REPO = HERE.parents[1]
PY = host.PYTHON


def judge(rc: int, output: str, engage: tuple[str, ...]) -> dict:
    """Pass/fail from a finished run (CPU-testable): no evidence of success is a failure."""
    missing = [p for p in engage if not re.search(p, output)]
    reasons = []
    if rc != 0:
        reasons.append(f"rc={rc}")
    if not output.strip():
        reasons.append("no output")
    if "Traceback (most recent call last)" in output:
        reasons.append("traceback")
    if missing:
        reasons.append("not engaged: " + ", ".join(missing))
    return {"pass": not reasons, "reasons": reasons}


def backlog_entry(p: Probe) -> dict:
    return {
        "key": f"recover-{p.key}",
        "minutes": p.minutes,
        "argv": [
            "scripts/dev/gpuq",
            "run",
            "--priority",
            "-1",
            "--label",
            f"recover-{p.key}",
            "--mem-gb",
            str(p.mem_gb),
            "--timeout",
            str(p.minutes),
            "--",
            PY,
            "scripts/research/recover_probe.py",
            "run",
            p.key,
        ],
    }


def validate(probes: list[Probe]) -> list[str]:
    """Registry problems (CPU-testable): duplicate or malformed keys, missing script, no engagement check."""
    bad, seen = [], set()
    for p in probes:
        if not KEY_RE.match(p.key) or p.key in seen:
            bad.append(f"{p.key}: bad or duplicate key")
        seen.add(p.key)
        if not p.engage:
            bad.append(f"{p.key}: no engagement regex")
        if not p.rows:
            bad.append(f"{p.key}: no PROBES.md rows")
        script = next((a for a in p.argv if a.endswith((".py", ".sh"))), None)
        if script is None or not (REPO / script).exists():
            bad.append(f"{p.key}: script {script!r} not found under the repo")
    return bad


def run(key: str) -> int:
    probes = {p.key: p for p in all_probes()}
    if key not in probes:
        print(f"unknown probe {key}", file=sys.stderr)
        return 2
    p = probes[key]
    env = {**os.environ, **p.env}
    env["PYTHONPATH"] = f"{REPO / 'python'}:{env.get('PYTHONPATH', '')}"
    cmd = [PY if a == "python" else a for a in p.argv]
    proc = subprocess.Popen(
        cmd,
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    v = judge(rc, "".join(lines), p.engage)
    print("RECOVER_PROBE " + json.dumps({"key": key, "rows": p.rows, **v}))
    return 0 if v["pass"] else 1


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "run":
        return run(argv[1])
    probes = all_probes()
    if argv[:1] == ["list"]:
        for p in probes:
            print(p.key, ",".join(p.rows), p.minutes, p.mem_gb)
        return 0
    if argv[:1] == ["backlog"]:
        print(json.dumps([backlog_entry(p) for p in probes], indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
