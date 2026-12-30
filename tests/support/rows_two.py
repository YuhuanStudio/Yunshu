"""Two requests at once on a tiny checkpoint of a family (B-570): each must answer, and the one-row answers must hold.

The checkpoints are the zero-adaptation census's; ``tests/unit/test_two_rows_tiny_families.py`` runs one process per type."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROMPTS = ("alpha beta gamma delta", "one two three four five six seven eight nine")
NEW = 24


def one(model_type: str) -> dict:
    import mlx.core as mx
    import pytest

    gpu = bool(
        os.environ.get("YUNSHU_ROWS_TWO_GPU")
    )  # a gpuq job: what the CPU cannot load
    if not gpu:
        mx.set_default_device(mx.cpu)
    from tests.support import zeroadapt_census as census
    from tests.support.cpu_serve import chat, install_cpu_bitmask, serve, user
    from yunshu_engine import fallbacks, memory_admission
    from yunshu_engine.kernels import layer_rows

    mp = pytest.MonkeyPatch()
    if not gpu:
        install_cpu_bitmask(mp)
    mp.setattr(memory_admission, "PREFILL_STEP", 64)
    with tempfile.TemporaryDirectory(prefix=f"rows2-{model_type}-") as d:
        out = Path(d) / model_type
        why = census.build(model_type, out)
        if why is not None:
            return {"status": "untested", "msg": why[:200]}
        with serve(out, YUNSHU_APC_DISK=0) as (client, engine):
            if engine is None or getattr(client.app.state, "load_error", ""):
                return {
                    "status": "untested",
                    "msg": str(getattr(client.app.state, "load_error", ""))[:200],
                }

            def ask(prompt: str) -> tuple[int, str]:
                r = chat(client, user(prompt), max_tokens=NEW, ignore_eos=True)
                if r.status_code != 200:
                    return r.status_code, r.text[:200]
                choice = r.json()["choices"][0]
                return 200, str(choice["message"].get("content"))

            solo = [ask(p) for p in PROMPTS]
            if any(code != 200 for code, _ in solo):
                return {"status": "fail", "msg": f"solo {solo}"}
            before = layer_rows.STATS["calls"]
            pair: list = [None, None]
            threads = [
                threading.Thread(
                    target=lambda i=i: pair.__setitem__(i, ask(PROMPTS[i]))
                )
                for i in range(2)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(120)
            stacked = layer_rows.STATS["calls"] - before
            notes = {
                k: v
                for k, v in fallbacks.counts().items()
                if k.startswith("layer_rows")
            }
            bad = [p for p in pair if p is None or p[0] != 200]
            if bad:
                return {
                    "status": "fail",
                    "msg": f"two at once {pair}",
                    "stacked": stacked,
                }
            # what a row answers beside another is what it answers alone (float32 on the CPU, greedy)
            return {
                "status": "pass" if solo == pair else "fail",
                "msg": "" if solo == pair else f"alone {solo} beside {pair}",
                "stacked": stacked,
                "fallbacks": notes,
            }


def isolated(model_type: str, timeout: int = 300) -> dict:
    """``one`` in its own process: a native crash of one family must not take the others down."""
    try:
        run = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-m", "tests.support.rows_two", model_type],
            capture_output=True, text=True, timeout=timeout, cwd=REPO,
            env={**os.environ, "PYTHONPATH": f"{REPO / 'python'}{os.pathsep}{REPO}"},
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    lines = [x for x in run.stdout.splitlines() if x.startswith("VERDICT ")]
    if lines:
        if out := os.environ.get("YUNSHU_ROWS_TWO_OUT"):
            with open(out, "a") as f:
                f.write(f"{model_type} {lines[-1][8:]}\n")
            # A load refusal's public message omits its traceback. Preserve the
            # child diagnostics beside an explicitly requested census record.
            with open(out + ".stderr.log", "a") as f:
                f.write(f"\n--- {model_type} ---\n{run.stderr}\n")
        verdict = json.loads(lines[-1][8:])
        if verdict["status"] not in {"pass", "untested"}:
            print(run.stderr, file=sys.stderr)
        return verdict
    print(run.stderr, file=sys.stderr)
    return {"status": "crash", "msg": f"rc={run.returncode} {run.stderr}"}


if __name__ == "__main__":
    print("VERDICT " + json.dumps(one(sys.argv[1])), flush=True)
