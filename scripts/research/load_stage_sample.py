"""Where a model load's time goes (B-211; run under gpuq).

    load_stage_sample.py --repo CHECKOUT --model DIR --work DIR --out F.json

Starts CHECKOUT's server on a test port under ``-X importtime`` with a stack sampler in the process, waits for the model
to be loaded and stops it. The report: seconds from process start to the first log line of each load stage, the
functions of this repository that were on a stack in each gap between stages, and the slowest imports.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import collections
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

STAGES = [
    ("server_process", "Waiting for application startup"),
    ("weights_loaded", "Loaded model via mlx_vlm"),
    ("engine_loaded", "Engine loaded:"),
    ("first_plan", "layer plan:"),
    ("disk_cache", "APC disk tier at"),
    ("kernel_plans", "Family kernel plans built"),
    ("memory_probe", "Memory admission probe"),
    ("load_probe", "Load probe ok"),
]
DONE = "Load probe ok"

SAMPLER = """
import collections, json, os, sys, threading, time
out = open(os.environ["SAMPLE_OUT"], "a", buffering=1)
def sample():
    me = threading.get_ident()
    while True:
        stacks = []
        for ident, frame in list(sys._current_frames().items()):
            names = []
            while frame is not None:
                code = frame.f_code
                if "/yunshu_" in code.co_filename:
                    names.append(os.path.basename(code.co_filename) + ":" + code.co_name)
                frame = frame.f_back
            if names and ident != me:
                stacks.append(names[:4])
        out.write(json.dumps([time.time(), stacks]) + "\\n")
        time.sleep(0.02)
threading.Thread(target=sample, daemon=True).start()
sys.argv = ["yunshu"] + sys.argv[1:]
import runpy
runpy.run_module("yunshu_cli", run_name="__main__", alter_sys=True)
"""


def stage_times(lines: list[tuple[float, str]], start: float) -> dict[str, float]:
    """Seconds from ``start`` to the first line carrying each stage's text."""
    out: dict[str, float] = {}
    for at, line in lines:
        for name, text in STAGES:
            if name not in out and text in line:
                out[name] = round(at - start, 3)
    return out


def gap_functions(samples: list, start: float, times: dict[str, float], top: int = 6):
    """For each gap between consecutive stages: its length and the innermost repository function of the sampled stacks."""
    marks = [("start", 0.0)] + sorted(times.items(), key=lambda kv: kv[1])
    out = []
    for (_, a), (name, b) in zip(marks, marks[1:], strict=False):
        seen: collections.Counter = collections.Counter()
        for at, stacks in samples:
            if a <= at - start < b:
                seen.update({" < ".join(stack[:3]) for stack in stacks})
        out.append(
            {"until": name, "seconds": round(b - a, 3), "stacks": seen.most_common(top)}
        )
    return out


def slow_imports(log: str, top: int = 15) -> list[tuple[str, float]]:
    """Top-level imports of an ``-X importtime`` log by cumulative seconds."""
    got = re.findall(r"^import time:\s+\d+ \|\s+(\d+) \| (\S+)$", log, re.M)
    return [
        (name, int(us) / 1e6)
        for us, name in sorted(got, key=lambda g: -int(g[0]))[:top]
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location(
        "served", Path(__file__).with_name("qsa_rows_decline_served.py")
    )
    served = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(served)
    work = Path(args.work)
    (work / "home").mkdir(parents=True, exist_ok=True)
    samples_path = work / "samples.jsonl"
    samples_path.unlink(missing_ok=True)
    port = served.free_port()
    env = {
        **_hermetic.scrub()[0],
        "HOME": str(work / "home"),
        "PYTHONPATH": str(Path(args.repo) / "python"),
        "PYTHONUNBUFFERED": "1",
        "SAMPLE_OUT": str(samples_path),
    }
    lines: list[tuple[float, str]] = []
    start = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-X", "importtime", "-c", SAMPLER, "serve", "-m", args.model]
        + ["--port", str(port)],
        env=_hermetic.server_env(declared=env),
        cwd=args.repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    loaded = False
    try:
        for line in proc.stdout:
            lines.append((time.time(), line.rstrip("\n")))
            if not line.startswith("import time:"):
                print(line, end="", flush=True)
            if DONE in line:
                loaded = True
                break
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    if not loaded:
        print("the model did not load", file=sys.stderr)
        return 1
    samples = [
        json.loads(x) for x in samples_path.read_text().splitlines() if x.endswith("]")
    ]
    times = stage_times(lines, start)
    report = {
        "stages_s": times,
        "gaps": gap_functions(samples, start, times),
        "imports_s": slow_imports("\n".join(line for _, line in lines)),
    }
    print(json.dumps(report), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
