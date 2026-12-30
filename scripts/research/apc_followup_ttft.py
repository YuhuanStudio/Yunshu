"""Paired follow-up TTFT: cold prompts of 2K..32K tokens, then a grown agent conversation (``per_turn`` new tokens a turn).

Each arm starts a fresh process from its source tree on the same checkpoint; arms alternate per repetition. Cold sizes run
with max_tokens=1, conversation turns with 16 (greedy, the same text in every arm), so wall time is TTFT plus an equal
decode. ``recompute`` = prompt - cached is what the prefix cache did not reuse.

    python scripts/research/apc_followup_ttft.py --arm base=/tree --arm cand=/tree --model /path/model --out out.jsonl
"""

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from apc_branch_ab import SYSTEM, cached_of, chat  # noqa: E402
from memory_ab import code_doc  # noqa: E402

COLD_SIZES = (2000, 4000, 8000, 16000, 32000)
TOKENS_PER_UNIT = (
    1.25  # served tokens per code_doc unit (a 32000 unit doc served ~38K tokens)
)
HEADROOM = 600  # system, question and reply tokens on top of the documents


def max_context(model: str) -> int:
    cfg = json.loads((Path(model) / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    return int(cfg["max_position_embeddings"])


def launch(name, tree, model, port, rep, out):
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",  # this Mac only; a gpuq job may carry YUNSHU_HOST=0.0.0.0, which serve refuses without auth
    )
    log = open(f"{os.path.splitext(out)[0]}_{name}_{rep}.log", "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            model,
            "--port",
            str(port),
        ],
        cwd=tree,
        env=_hermetic.server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(900):
        try:
            urllib.request.urlopen(url + "/v1/models", timeout=2)
            return proc, url, log
        except Exception as exc:  # noqa: BLE001
            if proc.poll() is not None:
                tail = Path(log.name).read_text()[-400:]
                raise RuntimeError(
                    f"{name}: exited rc={proc.returncode}: {tail}"
                ) from exc
            time.sleep(1)
    raise RuntimeError(f"{name}: not ready")


def shutdown(proc, log):
    try:
        os.killpg(proc.pid, 2)
        proc.wait(60)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, 9)
    log.close()


def run_arm(name, tree, a, rep, emit):
    proc, url, log = launch(name, tree, a.model, a.port, rep, a.out)
    try:
        # warm-up on a prompt no later request shares
        chat(url, [{"role": "user", "content": code_doc(999 + rep, 600)}], 4)
        ctx = max_context(a.model)
        for size in (x for x in COLD_SIZES if x * TOKENS_PER_UNIT + HEADROOM < ctx):
            doc = code_doc(5000 + rep * 100 + size, size)
            msgs = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": doc + "\nName one function."},
            ]
            _, usage, secs = chat(url, msgs, 1)
            emit(
                dict(
                    arm=name,
                    rep=rep,
                    kind="cold",
                    step=f"cold{size}",
                    prompt=usage.get("prompt_tokens"),
                    cached=cached_of(usage),
                    secs=round(secs, 3),
                )
            )
        hist = [{"role": "system", "content": SYSTEM}]
        turns = min(a.turns, int((ctx - HEADROOM) // (a.per_turn * TOKENS_PER_UNIT)))
        for t in range(turns):
            doc = code_doc(rep * 1000 + t + 1, a.per_turn)
            hist.append(
                {"role": "user", "content": doc + f"\nQuestion {t}: name one function."}
            )
            out, usage, secs = chat(url, hist, 16)
            hist.append({"role": "assistant", "content": out or "ok"})
            p, c = usage.get("prompt_tokens", 0), cached_of(usage)
            emit(
                dict(
                    arm=name,
                    rep=rep,
                    kind="turn",
                    step=f"turn{t + 1}",
                    prompt=p,
                    cached=c,
                    recompute=p - c,
                    secs=round(secs, 3),
                )
            )
    finally:
        shutdown(proc, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=tree")
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--per-turn", type=int, default=1500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = [x.split("=", 1) for x in a.arm]
    with open(a.out, "a") as f:

        def emit(row):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps(row), flush=True)

        for rep in range(a.reps):
            for name, tree in arms if rep % 2 == 0 else arms[::-1]:
                run_arm(name, tree, a, rep, emit)
        emit(dict(complete=True))


if __name__ == "__main__":
    main()
