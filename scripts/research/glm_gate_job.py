"""One GLM merge-gate job: the concurrent admission probes (4 rows of 64K, 8 rows of 32K) and the APC variant restore, in
one process and one served model family. Every part runs even when an earlier one failed, so one GLM job gives every answer.

Each part is its own script run as a subprocess with the same argv it would get alone, so its output is unchanged. A part
passes only when it exits 0 and its last ``VERDICT`` line says PASS (a part with no verdict line fails closed). The gate
never sets ``YUNSHU_MAX_MEMORY_GB``: a variable inherited from the caller is removed from the child environment, so the
engine's own memory policy decides. Run under gpuq, one job per (model, version)."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
NO_OVERRIDE = "YUNSHU_MAX_MEMORY_GB"

# (part name, script, extra argv): the order is the order of execution.
PARTS = (
    (
        "admission_n4_ctx65536",
        "concurrent_admission.py",
        ["--n", "4", "--ctx", "65536"],
    ),
    (
        "admission_n8_ctx32768",
        "concurrent_admission.py",
        ["--n", "8", "--ctx", "32768"],
    ),
    ("apc_variant_restore", "apc_variant_restore.py", []),
)


def child_env(environ):
    """The environment of a part: the caller's, minus the memory ceiling override."""
    return {k: v for k, v in environ.items() if k != NO_OVERRIDE}


def part_argv(script, model, work, extra):
    return [
        sys.executable,
        str(SCRIPTS / script),
        "--model",
        model,
        "--work",
        work,
        *extra,
    ]


def parse_verdict(rc, out):
    """(ok, detail) of one part from its exit code and its full output. No VERDICT line is a failure."""
    verdicts = [ln.strip() for ln in out.splitlines() if ln.startswith("VERDICT ")]
    if not verdicts:
        return False, f"rc={rc} no VERDICT line"
    last = verdicts[-1]
    word = last.split()[1] if len(last.split()) > 1 else ""
    ok = rc == 0 and word == "PASS"
    return ok, f"rc={rc} {last}"


def run_part(name, script, extra, model, work):
    """Run one part as a subprocess, echo its output, and return (ok, detail)."""
    os.makedirs(work, exist_ok=True)
    proc = subprocess.Popen(
        part_argv(script, model, work, extra),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=child_env(os.environ),
    )
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    return parse_verdict(rc, "".join(lines))


def run_all(model, work, runner=None):
    """Every part in order. Returns the list of (name, ok, detail). ``runner`` defaults to run_part (looked up at call
    time, so a test can replace it)."""
    if runner is None:
        runner = run_part
    results = []
    for name, script, extra in PARTS:
        ok, detail = runner(name, script, extra, model, os.path.join(work, name))
        print(f"GLM_PART {name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        results.append((name, ok, detail))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args(argv)
    results = run_all(a.model, a.work)
    passed = all(ok for _, ok, _ in results)
    print(f"GLM_GATE {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
