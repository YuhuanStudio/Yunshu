"""Qwen4 engagement counters on a real decode: kernel fallbacks, optimization counters and the round driver's pipelining summary (one server, M5 via gpuq).

    qwen4_counters.py --model DIR --out F

Runs a short decode (1K prompt, 256 tokens), a second decode behind a repeated prompt (an APC hit) and two concurrent decodes, then
reads ``/kernel-fallbacks`` and ``/optimizations`` (under the debug router, found by trying the mounted prefixes) and the
``round driver idle:`` lines of the server log (decode steps, pipelined steps, blockers, lane one-row plan hits). Writes one JSON file
ending with ``"complete": true``; exits 1 at once if the first request fails.
"""

from __future__ import annotations

import argparse
import re
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

IDLE = re.compile(
    r"round driver idle: (?P<steps>\d+) decode steps \((?P<ahead>\d+) pipelined\), (?P<step_ms>[\d.]+) ms in a step, "
    r"(?P<gap_ms>[\d.]+) ms between steps; not pipelined by blocker: (?P<blockers>.*?); lane one-row plan hits: (?P<hits>\d+)"
)
PREFIXES = (
    "/debug",
    "/v1/yunshu/debug",
    "/v1/yunshu",
    "",
)  # the debug router is mounted only with YUNSHU_DEBUG_ROUTES=1


def idle_lines(log: str) -> list[dict]:
    """Every ``round driver idle`` summary of a server log as a dict (blockers kept as the logged text)."""
    out = []
    for m in IDLE.finditer(log):
        d = m.groupdict()
        out.append(
            {
                "decode_steps": int(d["steps"]),
                "pipelined": int(d["ahead"]),
                "step_ms": float(d["step_ms"]),
                "gap_ms": float(d["gap_ms"]),
                "blockers": d["blockers"],
                "lane_one_row_plan_hits": int(d["hits"]),
            }
        )
    return out


def facts(n: int) -> str:
    return " ".join(
        f"Ledger volume {i} sits on shelf {(i * 7) % 90}." for i in range(n)
    )


def get_json(http, suffix: str):
    for prefix in PREFIXES:
        r = http.get(f"{prefix}{suffix}")
        if r.status_code == 200:
            try:
                return {"path": f"{prefix}{suffix}", "data": r.json()}
            except ValueError:
                continue
    return {"path": None, "data": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    from m3sweep_jobs import routes_make_ctx, start_server, write

    res: dict = {
        "kind": "qwen4_counters",
        "model": Path(a.model).name,
        "steps": {},
        "complete": False,
    }
    srv = None
    try:
        srv = start_server(
            a.model,
            "counters",
            ["YUNSHU_APC_DISK=0", "YUNSHU_DEBUG_ROUTES=1"],
            timeout=a.timeout,
        )
        ctx = routes_make_ctx(srv, "", "vlm")

        def ask(prompt: str, tokens: int = 256):
            t0 = time.monotonic()
            r = ctx.oa.chat.completions.create(
                model=ctx.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt + "\nWrite a long story using these volumes.",
                    }
                ],
                max_tokens=tokens,
                temperature=0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return {
                "tokens": r.usage.completion_tokens,
                "prompt_tokens": r.usage.prompt_tokens,
                "s": round(time.monotonic() - t0, 2),
            }

        prompt = facts(70)
        res["steps"]["decode_1k"] = ask(prompt)
        res["steps"]["decode_1k_apc_hit"] = ask(prompt)
        results: list = []
        threads = [
            threading.Thread(target=lambda p=p: results.append(ask(p)))
            for p in (facts(60), facts(65))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        res["steps"]["concurrent2"] = results
        time.sleep(2.0)  # the driver logs its idle summary when the last row leaves
        res["kernel_fallbacks"] = get_json(ctx.http, "/kernel-fallbacks")
        res["optimizations"] = get_json(ctx.http, "/optimizations")
        res["round_driver_idle"] = idle_lines(srv.log_tail(400))
        res["complete"] = True
        res["pass"] = True
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        res["pass"] = False
    finally:
        if srv:
            srv.kill()
    write(a.out, res)
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
