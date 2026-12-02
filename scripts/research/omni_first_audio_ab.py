"""Qwen3-Omni first-text / first-audio / total time of /v1/omni/speech/stream on two trees (before and after the Thinker became a round-driver
row), one server per tree, the same text turns (ISSUES_1130 A4 / REFACTOR_AUDIT_PATH_1128 G).

    gpuq submit --label X --priority 8 --mem-gb 60 -- python scripts/research/omni_first_audio_ab.py MODEL --old TREE --new TREE --out OUT.json

Per tree: one warm-up turn, then REPS measured turns (each with its own prompt so nothing is cached); the JSON holds every turn and the
per-tree medians of first_text_s, first_audio_s and the total time. Fails closed: a tree whose server does not start, a turn with an error
or without audio is an error.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPS = 4
PROMPTS = [
    "Reply with exactly one word: ALPHA",
    "What is 2 + 3? Answer with just the number.",
    "Name the capital of France in one word.",
    "Say the word hello and nothing else.",
    "Name one primary colour.",
]


def serve(tree: str, model: str, port: int, log_path: Path) -> subprocess.Popen:
    env = dict(
        os.environ,
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_CONSOLE="0",
    )
    log = open(log_path, "w")  # noqa: SIM115
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            model,
            "--port",
            str(port),
            "--no-console",
        ],
        cwd=tree,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def measure(tree: str, model: str, port: int, out_dir: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import probe_omni_http as probe

    log_path = out_dir / f"omni-{Path(tree).name}.server.log"
    proc = serve(tree, model, port, log_path)
    url = f"http://127.0.0.1:{port}"
    turns = []
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"server of {tree} exited rc={proc.returncode}: {log_path.read_text()[-400:]}"
                    ) from None
                time.sleep(1)
        else:
            raise RuntimeError(f"server of {tree} not ready")
        for i in range(REPS + 1):
            payload = {
                "text": PROMPTS[i % len(PROMPTS)] + f" [{i}]",
                "thinker_max_new_tokens": 24,
            }
            t = probe.turn(url, payload)
            t["warmup"] = i == 0
            turns.append(t)
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)
    kept = [t for t in turns if not t["warmup"]]
    bad = [
        t
        for t in kept
        if t.get("error") or not t.get("first_audio_s") or not t.get("first_text_s")
    ]
    if bad:
        raise RuntimeError(
            f"{tree}: {len(bad)} of {len(kept)} turns without text or audio: {bad[:1]}"
        )
    med = lambda k: round(statistics.median(t[k] for t in kept), 3)  # noqa: E731
    total = [round(t["done"].get("total_s", 0) or 0, 3) for t in kept if t.get("done")]
    return {
        "tree": tree,
        "turns": turns,
        "first_text_s": med("first_text_s"),
        "first_audio_s": med("first_audio_s"),
        "done_total_s": total,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18991)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "model": a.model,
        "old": measure(a.old, a.model, a.port, out.parent),
        "new": measure(a.new, a.model, a.port + 1, out.parent),
    }
    for key in ("first_text_s", "first_audio_s"):
        res[f"{key}_new_over_old"] = round(res["new"][key] / res["old"][key], 3)
    out.write_text(json.dumps(res, indent=1))
    print(
        "DONE",
        {k: res[k] for k in res if k.endswith("over_old")},
        res["old"]["first_audio_s"],
        res["new"]["first_audio_s"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
