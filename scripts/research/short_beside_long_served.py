"""TTFT of short questions while a very long prompt prefills (B-229; run under gpuq).

    short_beside_long_served.py --repo CHECKOUT --model DIR --work DIR --out F.json

One server on a test port: a short question alone three times, then one long prompt, and from ``--after`` s on, short
questions one after another until the long prompt's first token. A short question counts as beside the long one when it was
sent before that token. PASS when there is at least one and the worst of their TTFTs is within ``TARGET_S``.
Any request error fails the run (exit 1).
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
import concurrent.futures as cf
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

TARGET_S = 3.0

_spec = importlib.util.spec_from_file_location(
    "qsa_rows_decline_served", Path(__file__).with_name("qsa_rows_decline_served.py")
)
served = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(served)


def short(i: int) -> list[dict]:
    return [{"role": "user", "content": f"Name one colour of bird number {i}."}]


def verdict(shorts: list[dict], long_first: float) -> dict:
    ttft = [round(r["first"] - r["sent"], 3) for r in shorts if r["sent"] < long_first]
    worst = max(ttft) if ttft else None
    return {
        "beside": len(ttft),
        "ttft_s": ttft,
        "worst_s": worst,
        "verdict": "PASS" if ttft and worst <= TARGET_S else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=3800)
    ap.add_argument("--after", type=float, default=2.0)
    args = ap.parse_args(argv)
    work = Path(args.work)
    (work / "home").mkdir(parents=True, exist_ok=True)
    port = served.free_port()
    env = {
        **_hermetic.scrub()[0],
        "HOME": str(work / "home"),
        "PYTHONPATH": str(Path(args.repo) / "python"),
    }
    with open(work / "server.log", "wb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "yunshu_cli", "serve", "-m", args.model]
            + ["--port", str(port)],
            env=_hermetic.server_env(declared=env),
            cwd=args.repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            served.wait_up(proc, port)
            model = served.model_name(port)
            served.stream(port, model, short(0), 8)
            alone = [served.stream(port, model, short(i), 8) for i in (1, 2, 3)]
            with cf.ThreadPoolExecutor(1) as pool:
                long = pool.submit(
                    served.stream,
                    port,
                    model,
                    [
                        {
                            "role": "user",
                            "content": served.long_text("big", args.lines),
                        }
                    ],
                    8,
                )
                time.sleep(args.after)
                shorts = []
                while not long.done() and len(shorts) < 12:
                    shorts.append(
                        served.stream(port, model, short(10 + len(shorts)), 8)
                    )
                    time.sleep(1.0)
                big = long.result()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    report = {
        "alone_ttft_s": [round(r["first"] - r["sent"], 3) for r in alone],
        "long_prompt_tokens": big["prompt_tokens"],
        "long_ttft_s": round(big["first"] - big["sent"], 3),
        **verdict(shorts, big["first"]),
    }
    print(json.dumps(report), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
