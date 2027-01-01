"""The prefill-capture census: every tiny-checkpoint family must produce a capture window.

  python -m kldcap.family_census [FAMILY ...]        one short gpuq job per family (the tiny checkpoint on the GPU: seconds), all queued together

The Inkling-2 ab ended kld_ref / kld_ref_decode INFRA ("the capture hook wrote no window") because the generic hook read a cache offset its caches do not expose. This walks the
families through ``family_probe`` and prints one row each; exit 1 when any family has no window. It is a script, not a pytest test: the unit suite sandboxes subprocesses and the gpuq
directory, and the families are GPU jobs by design (on the CPU device dsv4 and inkling2 did not finish in 10 minutes).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_S = 7200  # one family's gpuq job: the queue wait (short jobs interleave between the long ones, so hours behind p6 work) plus seconds of GPU


def job_output(out: str) -> str:
    """``gpuq run`` prints a status line naming the job's log (``log=PATH``), not the job's own output: the probe's result is in that log."""
    for part in out.split():
        if part.startswith("log=") and Path(part[4:]).exists():
            return out + "\n" + Path(part[4:]).read_text(errors="replace")
    return out


def judge(out: str, returncode: int) -> tuple[bool, dict | str]:
    """(ok, the probe's result or why there is none) for the output of one family's gpuq job (its status line plus the log it names)."""
    out = job_output(out)
    line = next((x for x in reversed(out.splitlines()) if x.startswith('{"arch"')), "")
    try:
        got = json.loads(line)
    except ValueError:
        return False, f"no result (rc {returncode}): {out[-300:]}"
    return bool(got["window"]) and got["positions"] >= got["prompt_tokens"] - 1, got


def families(only: list[str]) -> list[str]:
    sys.path.insert(0, str(ROOT / "python"))
    from yunshu_verify import tinyckpt

    out = []
    for name in only or tinyckpt.arch_names():
        try:
            tinyckpt.resolve(f"tiny://{name}")
        except FileNotFoundError:
            continue
        out.append(name)
    return out


def main(argv: list[str]) -> int:
    from yunshu_verify import tinyckpt

    found = families(argv)
    if not found:
        print(
            "no tiny checkpoint is built here (python -m yunshu_verify.tinyckpt build ARCH)",
            file=sys.stderr,
        )
        return 2
    from yunshu_verify import paths

    env = {
        **os.environ,
        "GPUQ_DIR": os.environ.get("GPUQ_DIR") or paths.GPUQ_DIR_DEFAULT,
    }
    probe_env = f"PYTHONPATH={ROOT / 'python'}:{ROOT}:{ROOT / 'scripts'}"
    jobs = {
        name: subprocess.Popen(
            [
                str(ROOT / "scripts" / "dev" / "gpuq"),
                "run",
                "--label",
                f"kld-capture-family-{name}",
                "--short",
                "--priority",
                "5",
                "--mem-gb",
                "16",
                "--timeout",
                "9",
                "--",
                "env",
                probe_env,
                sys.executable,
                "-m",
                "kldcap.family_probe",
                str(tinyckpt.resolve(f"tiny://{name}")),
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for name in found
    }
    bad = 0
    for name, proc in jobs.items():
        try:
            out, _ = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            print(f"{name:18} FAIL the gpuq job did not finish in {TIMEOUT_S} s")
            bad += 1
            continue
        ok, got = judge(out, proc.returncode)
        bad += not ok
        print(
            f"{name:18} {'ok  ' if ok else 'FAIL'} {json.dumps(got) if isinstance(got, dict) else got}"
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
