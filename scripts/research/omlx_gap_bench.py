"""Same-machine decode comparison of Yunshu and an oMLX dev checkout on one Qwen4 checkpoint (GPU; submit through gpuq).

    python omlx_gap_bench.py --engine yunshu|omlx --model DIR --mode off|mtp|dflash [--drafter DIR] [--reps 3] --out OUT.json

One server per run (an isolated HOME, killed with SIGKILL on exit). Every cell is greedy (temperature 0, thinking off), streamed over
/v1/chat/completions; decode tok/s = (completion_tokens - 1) / (last chunk - first token). The text hash of each cell is kept so the
modes can be checked for identity (spec on == spec off). Fails closed: a cell with no usage count, a server that dies, or a cell whose
completion is more than 5 % shorter than asked (unless it ended on a stop) is an error and the script exits nonzero at once.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

PROSE = "Write a long, detailed essay about the history of the printing press and its effect on science. Do not stop early."
CODE = "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. Do not stop early."
MATH = (
    "Solve step by step, showing every algebraic step: find all real x with x^4 - 10x^3 + 35x^2 - 50x + 24 = 0, then compute the sum of "
    "the squares of the roots, the sum of the reciprocals of the roots, and prove each result with Vieta's formulas. Do not stop early."
)

# (name, prompt kind, max_tokens, concurrency)
CELLS = [
    ("greedy160", "prose", 160, 1),
    ("prose1k", "prose", 1024, 1),
    ("code1k", "code", 1024, 1),
    ("math1k", "math", 1024, 1),
    ("code512", "code", 512, 1),
    (
        "code384",
        "code",
        384,
        1,
    ),  # solo reference for the c4 rows' text hashes (solo == concurrent)
    ("code_c4", "code", 384, 4),
    (
        "mix_c4",
        "mix",
        384,
        4,
    ),  # four DIFFERENT prompts: experts overlap little, unlike the identical c4 rows
]
MIX = [
    PROSE,
    CODE,
    MATH,
    "Explain in detail how a transformer language model is trained and served. Do not stop early.",
]


def decode_tps(first_s: float, last_s: float, completion_tokens: int) -> float:
    """Decode tokens per second after the first token; raises on a degenerate stream."""
    if completion_tokens < 2 or last_s <= first_s:
        raise ValueError(
            f"degenerate stream: {completion_tokens} tokens in {last_s - first_s:.4f} s"
        )
    return (completion_tokens - 1) / (last_s - first_s)


def aggregate_tps(rows: list[tuple[float, float, int]]) -> float:
    """Total tokens over the window from the earliest first token to the latest last token (concurrent rows)."""
    start = min(r[0] for r in rows)
    end = max(r[1] for r in rows)
    tokens = sum(r[2] - 1 for r in rows)
    if end <= start:
        raise ValueError("empty window")
    return tokens / (end - start)


def omlx_settings(model_name: str, mode: str, drafter: str | None) -> dict:
    """The per-model settings file of an oMLX base path for one mode."""
    s: dict = {"mtp_enabled": False, "dflash_enabled": False, "trust_remote_code": True}
    if mode == "mtp":
        s["mtp_enabled"] = True
    elif mode == "dflash":
        if not drafter:
            raise ValueError("dflash needs --drafter")
        s.update(
            dflash_enabled=True,
            dflash_draft_model=drafter,
            dflash_verify_mode="adaptive",
            dflash_draft_quant_enabled=True,
            dflash_draft_quant_weight_bits=4,
            dflash_draft_quant_group_size=64,
        )
    elif mode != "off":
        raise ValueError(mode)
    return {"version": 1, "models": {model_name: s}}


def prompt_text(kind: str, row: int = 0) -> str:
    if kind == "mix":
        return MIX[row % len(MIX)]
    return {"prose": PROSE, "code": CODE, "math": MATH}[kind]


def stream_cell(
    url: str, model: str, prompt: str, max_tokens: int, timeout: float
) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    first = last = None
    text: list[str] = []
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = (ch.get("delta") or {}).get("content") or (
                    ch.get("delta") or {}
                ).get("reasoning_content")
                if delta:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(delta)
                finish = ch.get("finish_reason") or finish
    if usage is None or first is None:
        raise RuntimeError("no usage or no content in the stream")
    return {
        "first": first,
        "last": last,
        "tokens": int(usage["completion_tokens"]),
        "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16],
        "finish": finish,
    }


class Server:
    def __init__(self, cmd: list[str], env: dict, log: Path, port: int):
        self.cmd, self.env, self.log, self.port = cmd, env, log, port
        self.proc: subprocess.Popen | None = None

    def start(self, timeout: float = 900.0) -> None:
        with open(self.log, "wb") as out:
            self.proc = subprocess.Popen(
                self.cmd,
                env=self.env,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited rc={self.proc.returncode}; see {self.log}"
                )
            for path in ("/health", "/v1/models"):
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{self.port}{path}", timeout=3
                    ).read()
                    return
                except Exception:
                    pass
            time.sleep(3)
        raise RuntimeError("server did not come up")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()


def build_server(args, work: Path) -> tuple[Server, str]:
    port = args.port
    home = work / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HOME": str(home)}
    for kv in args.env or []:
        key, _, value = kv.partition("=")
        if not key or not _:
            raise ValueError(f"--env needs KEY=VALUE, got {kv!r}")
        env[key] = value
    model = Path(args.model)
    if args.engine == "yunshu":
        cmd = [
            str(Path(args.yunshu_bin)),
            "serve",
            "-m",
            str(model),
            "--port",
            str(port),
        ]
        for kv in args.set or []:
            cmd += ["--set", kv]
        return Server(cmd, env, work / "server.log", port), model.name
    mdir = work / "models"
    mdir.mkdir()
    (mdir / model.name).symlink_to(model)
    base = work / "omlx-base"
    base.mkdir()
    (base / "model_settings.json").write_text(
        json.dumps(omlx_settings(model.name, args.mode, args.drafter))
    )
    cmd = [
        str(Path(args.omlx_bin)),
        "serve",
        "--model-dir",
        str(mdir),
        "--base-path",
        str(base),
        "--port",
        str(port),
        "--max-concurrent-requests",
        "8",
    ]
    return Server(cmd, env, work / "server.log", port), model.name


def run(args) -> dict:
    work = Path(tempfile.mkdtemp(prefix="omlxgap-", dir=args.work_dir))
    server, name = build_server(args, work)
    url = f"http://127.0.0.1:{args.port}"
    out: dict = {
        "engine": args.engine,
        "mode": args.mode,
        "model": str(args.model),
        "cells": {},
        "server_log": str(server.log),
    }
    try:
        server.start()
        warm = stream_cell(url, name, PROSE, 64, 600)  # compile / warm up
        print(f"warm: {warm['tokens']} tokens", flush=True)
        for cell, kind, max_tokens, conc in CELLS:
            if args.cells and cell not in args.cells.split(","):
                continue
            reps = []
            for rep in range(args.reps + 1):  # the first rep of a cell is discarded
                results: list[dict] = []
                errs: list[BaseException] = []

                def one(row: int = 0) -> None:
                    try:
                        results.append(
                            stream_cell(
                                url, name, prompt_text(kind, row), max_tokens, 900
                            )
                        )
                    except BaseException as e:  # noqa: BLE001
                        errs.append(e)

                threads = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                if errs or len(results) != conc:
                    raise RuntimeError(f"{cell} rep {rep}: {errs or 'missing results'}")
                for r in results:
                    if r["finish"] != "stop" and r["tokens"] < 0.95 * max_tokens:
                        raise RuntimeError(
                            f"{cell}: short completion {r['tokens']} of {max_tokens}"
                        )
                rows = [(r["first"], r["last"], r["tokens"]) for r in results]
                tps = aggregate_tps(rows) if conc > 1 else decode_tps(*rows[0])
                if rep:
                    reps.append(
                        {
                            "tps": tps,
                            "tokens": [r["tokens"] for r in results],
                            "sha": [r["sha"] for r in results],
                        }
                    )
                print(f"{cell} rep {rep}: {tps:.1f} tok/s", flush=True)
            out["cells"][cell] = {
                "median_tps": statistics.median(r["tps"] for r in reps),
                "reps": reps,
            }
        print(
            "RESULT "
            + json.dumps(
                {c: round(v["median_tps"], 1) for c, v in out["cells"].items()}
            ),
            flush=True,
        )
    finally:
        server.stop()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["yunshu", "omlx"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["off", "mtp", "dflash"], default="off")
    ap.add_argument("--drafter")
    ap.add_argument("--set", action="append", help="yunshu: KEY=VALUE passed as --set")
    ap.add_argument(
        "--env", action="append", help="KEY=VALUE added to the server environment"
    )
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cells", help="comma-separated cell names (default: all)")
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--out", required=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from yunshu_verify import paths as host

    ap.add_argument(
        "--yunshu-bin",
        default=str(Path(host.MAIN_CHECKOUT) / ".venv" / "bin" / "yunshu"),
    )
    ap.add_argument(
        "--omlx-bin", default=str(host.BUILD_ROOT / "venvs/omlx-dev/bin/omlx")
    )
    ap.add_argument("--work-dir", default=str(host.BUILD_ROOT / "tmp"))
    args = ap.parse_args()
    try:
        res = run(args)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
