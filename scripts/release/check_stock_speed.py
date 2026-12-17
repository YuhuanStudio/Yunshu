"""Speed floor: a running Yunshu server must decode at least as fast as stock mlx-vlm on the same checkpoint.

The gate runs this for families that only the generic layer serves (Gemma 4) and for Flash-Next, where a
slowdown against the upstream path would otherwise go unseen. Same prompt, greedy, thinking off, the same
streaming client against both servers (stock ``python -m mlx_vlm.server`` is started here on its own port and
killed on exit); one untimed warm-up per case, the median of ``--repeats``, the two sides alternating which goes
first. ratio = yunshu / stock decode tok/s per case; FAIL when the geometric mean is below ``--min-geomean`` or any
case is below ``--min-ratio``. Text agreement is recorded, not required: batch-invariant kernels may differ from
stock in near-ties.

    python scripts/release/check_stock_speed.py --url http://127.0.0.1:18764 --model <ckpt> --served-name <name> \\
        --output runs/stock-speed.json

Prints one JSON summary line; exit 0 = PASS, 1 = FAIL, 2 = could not measure, 3 = CONTENDED
(``--retry-contended`` waits for a quiet CPU window and retries once, as check_server_path does).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("scripts/dev", "scripts/release", "scripts/research"):
    sys.path.insert(0, str(ROOT / sub))

from check_server_path import geometric_mean, judge  # noqa: E402
from gpuq_contention import (  # noqa: E402
    server_path_attempts,
    wait_for_quiet,
    was_contended,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

STOCK_PY = os.environ.get(
    "STOCK_MLXVLM_PY",
    str(host.COMPETITORS / "venvs/mlx-vlm-0.7.11/bin/python"),
)


def case_ratio(yunshu: list[float], stock: list[float]) -> float | None:
    """Median yunshu tok/s over median stock tok/s; None when either side never produced a rate."""
    ys, ss = [x for x in yunshu if x], [x for x in stock if x]
    if not ys or not ss:
        return None
    return statistics.median(ys) / statistics.median(ss)


def verdict(cases: list[dict], min_case: float, min_geomean: float) -> str:
    """PASS / FAIL / ERROR from the per-case ratios; a case with no rate on either side is an error."""
    ratios = [c["ratio"] for c in cases]
    if not cases or any(r is None for r in ratios):
        return "ERROR"
    return judge(ratios, True, True, min_case, min_geomean)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_stock(model: str, port: int, log: Path) -> subprocess.Popen:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"stock server port {port} unavailable: {exc}") from exc
    cmd = [STOCK_PY, "-m", "mlx_vlm.server", "--model", model, "--host", "127.0.0.1"]
    cmd += ["--port", str(port)]
    return subprocess.Popen(
        cmd, stdout=log.open("wb"), stderr=subprocess.STDOUT, start_new_session=True
    )


def stock_log_path(log: Path) -> Path:
    """Reserve a distinct log for each invocation, including contention retries."""
    if log == Path("/dev/null"):
        return log
    log.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=log.stem + "-", suffix=log.suffix, dir=log.parent
    )
    os.close(fd)
    return Path(name)


def check_stock_result(result: dict, key: str, log: Path) -> None:
    rate = result.get("decode_tps")
    if (
        not str(result.get("text") or "").strip()
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate <= 0
    ):
        try:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
        except OSError as exc:
            tail = f"(log unavailable: {exc})"
        raise RuntimeError(
            f"stock {key}: empty text or invalid decode speed {rate!r}; last lines of {log}:\n{tail}"
        )


def stop(proc: subprocess.Popen) -> None:
    """kill -9 the stock server's whole process group: nothing may outlive the check."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 900.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"stock server exited rc={proc.returncode}")
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            return
        except Exception:
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2).read()
                return
            except Exception:
                time.sleep(2)
    raise RuntimeError("stock server not ready")


def measure(a) -> dict:
    from probe_server_path import messages_for, run_http

    started = time.time()
    port = a.stock_port or free_port()
    surl = f"http://127.0.0.1:{port}"
    # --record: the stock server alone (no Yunshu server resident: a 77 GB checkpoint must not be loaded twice);
    # --replay: the Yunshu server alone against that file. Default: both at once, alternating.
    replay = json.loads(a.replay.read_text()) if a.replay else None
    log = stock_log_path(a.stock_log) if not replay else a.stock_log
    proc = None if replay else start_stock(a.model, port, log)
    recorded: dict = {}
    cases = []
    import prompt_len

    # a context > 0 fits the served prompt length with the checkpoint's own tokenizer (messages_for needs it)
    tok = prompt_len.load_tokenizer(a.model) if any(c > 0 for c in a.contexts) else None
    try:
        if proc:
            wait_ready(surl, proc)
        for ctx in a.contexts:
            for task in a.tasks:
                msgs = messages_for(task, ctx, tok)
                key = f"{task}@{ctx}"
                if a.record:
                    warm_s = run_http(surl, a.model, msgs, a.max_tokens)
                    check_stock_result(warm_s, key + " warmup", log)
                    samples = [
                        run_http(surl, a.model, msgs, a.max_tokens)
                        for _ in range(a.repeats)
                    ]
                    for sample in samples:
                        check_stock_result(sample, key, log)
                    recorded[key] = {
                        "text": warm_s["text"],
                        "tps": [sample["decode_tps"] for sample in samples],
                    }
                    continue
                if replay:
                    rec = replay["cases"][key]
                    for rate in rec["tps"]:
                        check_stock_result(
                            {"text": rec["text"], "decode_tps": rate},
                            key + " replay",
                            a.replay,
                        )
                    if not rec["tps"]:
                        raise RuntimeError(
                            f"stock {key}: replay has no samples in {a.replay}"
                        )
                    warm_y = run_http(a.url, a.served_name, msgs, a.max_tokens)
                    yr = [
                        run_http(a.url, a.served_name, msgs, a.max_tokens)["decode_tps"]
                        or 0.0
                        for _ in range(a.repeats)
                    ]
                    sr = rec["tps"]
                    ratio = case_ratio(yr, sr)
                    cases.append(
                        {
                            "task": task,
                            "context": ctx,
                            "yunshu_tps": round(statistics.median(yr), 2),
                            "stock_tps": round(statistics.median(sr), 2),
                            "ratio": None if ratio is None else round(ratio, 3),
                            "same_text": warm_y["text"] == rec["text"],
                        }
                    )
                    continue
                warm_y = run_http(a.url, a.served_name, msgs, a.max_tokens)
                warm_s = run_http(surl, a.model, msgs, a.max_tokens)
                check_stock_result(warm_s, key + " warmup", log)
                yr, sr = [], []
                for rep in range(a.repeats):
                    order = (
                        [("y", a.url, a.served_name), ("s", surl, a.model)]
                        if rep % 2 == 0
                        else [("s", surl, a.model), ("y", a.url, a.served_name)]
                    )
                    for who, url, name in order:
                        r = run_http(url, name, msgs, a.max_tokens)
                        if who == "s":
                            check_stock_result(r, key, log)
                        (yr if who == "y" else sr).append(r["decode_tps"] or 0.0)
                ratio = case_ratio(yr, sr)
                cases.append(
                    {
                        "task": task,
                        "context": ctx,
                        "yunshu_tps": round(statistics.median(yr), 2),
                        "stock_tps": round(statistics.median(sr), 2),
                        "ratio": None if ratio is None else round(ratio, 3),
                        "same_text": warm_y["text"] == warm_s["text"],
                    }
                )
    finally:
        if proc:
            stop(proc)
    if a.record:
        a.record.parent.mkdir(parents=True, exist_ok=True)
        a.record.write_text(json.dumps({"cases": recorded}))
        return {"status": "PASS", "recorded": str(a.record), "cases": list(recorded)}
    ratios = [c["ratio"] for c in cases if c["ratio"] is not None]
    g = geometric_mean(ratios)
    return {
        "status": verdict(cases, a.min_ratio, a.min_geomean),
        "contended": was_contended(started, time.time()),
        "started": started,
        "ended": time.time(),
        "model": a.model,
        "stock_python": STOCK_PY,
        "worst_ratio": min(ratios) if ratios else None,
        "min_ratio": a.min_ratio,
        "geomean_ratio": None if g is None else round(g, 4),
        "min_geomean": a.min_geomean,
        "same_text": all(c["same_text"] for c in cases),
        "text_check": "recorded",
        "cases": cases,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", required=True, help="the running Yunshu server")
    ap.add_argument("--model", required=True, help="checkpoint dir both engines load")
    ap.add_argument("--served-name", required=True)
    # 0 = a free port (12-17: the default 18999 was a resident console's port, so the stock check talked to the console)
    ap.add_argument("--stock-port", type=int, default=0)
    ap.add_argument("--stock-log", type=Path, default=Path("/dev/null"))
    ap.add_argument("--tasks", nargs="+", default=["code", "prose"])
    ap.add_argument("--contexts", type=int, nargs="+", default=[0, 8192])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-ratio", type=float, default=0.90)
    ap.add_argument("--min-geomean", type=float, default=0.97)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--retry-contended", action="store_true")
    ap.add_argument(
        "--record",
        type=Path,
        help="measure stock alone (no Yunshu server needed) into this file",
    )
    ap.add_argument(
        "--replay",
        type=Path,
        help="measure the Yunshu server alone against a --record file",
    )
    a = ap.parse_args(argv)
    try:
        if a.retry_contended and not a.record:
            summary = server_path_attempts(
                lambda: measure(a),
                before_retry=lambda: wait_for_quiet(os.getpgrp()),
            )
        else:
            summary = measure(a)
    except Exception as exc:  # could not measure: never a pass
        summary = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return {"PASS": 0, "FAIL": 1, "CONTENDED": 3}.get(summary["status"], 2)


if __name__ == "__main__":
    sys.exit(main())
