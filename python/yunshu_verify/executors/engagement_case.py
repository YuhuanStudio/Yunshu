"""``engagement_case``: an optimization ran on the real serving path, read from the engine's engagement counters.

The counters (``yunshu_engine/engagement.py``, reported as ``optimizations`` in ``GET /v1/yunshu/status``) are read before
and after the ``request`` steps; every counter in ``counters`` must have risen by at least ``min`` (default 1), and a counter in
``unchanged`` must not have moved (a path the request must not take). A counter that never appeared is 0. A silent fallback or a
removed optimization leaves its counter flat and fails the cell, naming the counter.

    [cell.engaged_one_token_greedy]
    kind = "engagement_case"
    counters = ["one_token_greedy"]
    request = [{method = "POST", path = "/v1/chat/completions", json = {...}, headers = {...}}]

``chips = ["M1", "M2", "M3", "M4"]`` runs the cell only on those Apple chip generations (N/A elsewhere, the chip named): an optimization that
exists for one hardware class (the pre-NAX chunked SDPA) is proved where it can engage. ``expect_status`` on a request is the status it must answer (default 200: a refusal path counts a 400); ``settle_s`` waits that long after the requests before the counters are read (an idle-time optimization); ``abort = true`` on a streamed request (``stream = true`` in its json) reads the first data line and drops the connection (a client that disconnects: the cancel path), then the next request or the settle wait goes on; ``concurrent = true`` sends every request at once; ``absolute = true`` judges the counter's value (a counter bumped at load).
"""

from __future__ import annotations

import concurrent.futures
import re
import subprocess
import time

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from .http_case import _sub


def validate(cell: Cell) -> None:
    p = cell.params
    for key in ("counters", "request"):
        if not (isinstance(p.get(key), list) and p[key]):
            raise ValueError(f"engagement_case needs `{key}`: a non-empty list")
    if not all(isinstance(c, str) and c for c in p["counters"]):
        raise ValueError("counters are names")
    for r in p["request"]:
        if not (
            isinstance(r, dict)
            and r.get("method") in ("GET", "POST")
            and str(r.get("path", "")).startswith("/")
        ):
            raise ValueError("each request is {method, path, json?}")
    if "prompt_words" in p and not (
        isinstance(p["prompt_words"], int) and 100 <= p["prompt_words"] <= 200000
    ):
        raise ValueError("prompt_words is an integer in [100, 200000]")
    if "min" in p and not (isinstance(p["min"], int) and p["min"] >= 1):
        raise ValueError("min is an integer >= 1")
    if "unchanged" in p and not isinstance(p["unchanged"], list):
        raise ValueError("unchanged is a list of counter names")
    if "chips" in p and not (
        isinstance(p["chips"], list)
        and p["chips"]
        and all(isinstance(c, str) and re.fullmatch(r"M\d", c) for c in p["chips"])
    ):
        raise ValueError('chips is a non-empty list like ["M3"]')
    if "settle_s" in p and not (
        isinstance(p["settle_s"], (int, float)) and 0 < p["settle_s"] <= 600
    ):
        raise ValueError("settle_s is a number of seconds in (0, 600]")
    if not all(isinstance(r.get("expect_status", 200), int) for r in p["request"]):
        raise ValueError("expect_status is an integer")
    if not all(isinstance(r.get("abort", False), bool) for r in p["request"]):
        raise ValueError("abort is a boolean")
    for key in ("concurrent", "absolute"):
        if key in p and not isinstance(p[key], bool):
            raise ValueError(f"{key} is a boolean")


def chip_generation() -> str:
    """``M3`` for "Apple M3 Max" (the host the session and its server run on); "" when it cannot be read."""
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    m = re.search(r"Apple (M\d+)", brand)
    return m.group(1) if m else ""


def counters(ctx: Ctx) -> dict[str, int]:
    r = ctx.client.get("/v1/yunshu/status", timeout=60)
    if r.status_code != 200:
        raise Fail(f"GET /v1/yunshu/status -> {r.status_code}")
    opt = r.json().get("optimizations")
    if not isinstance(opt, dict):
        raise Fail(
            "/v1/yunshu/status has no `optimizations` (the engine has no engagement counters)"
        )
    return {k: int((v or {}).get("count", 0)) for k, v in opt.items()}


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    if p.get("chips") and chip_generation() not in p["chips"]:
        return Outcome(
            "N/A",
            [
                f"runs only on {'/'.join(p['chips'])} (this host: {chip_generation() or 'unknown'})"
            ],
        )
    saved = dict(ctx.vars)
    if (
        "prompt_words" in p
    ):  # ${long_prompt}: a cold (nonce-prefixed) prompt of about that many tokens
        saved["long_prompt"] = f"[{saved.get('nonce', 'n')}] " + " ".join(
            f"item{i % 97}" for i in range(int(p["prompt_words"]))
        )
    before = counters(ctx)

    def send(r):
        kw = {"timeout": float(r.get("timeout", 900))}
        if "json" in r:
            kw["json"] = _sub(r["json"], saved)
        if "headers" in r:
            kw["headers"] = _sub(r["headers"], saved)
        if r.get("abort"):
            with ctx.client.stream(r["method"], r["path"], **kw) as streamed:
                if streamed.status_code != int(r.get("expect_status", 200)):
                    raise Fail(
                        f"{r['method']} {r['path']} -> {streamed.status_code} (streamed, aborted)"
                    )
                for line in streamed.iter_lines():
                    if line.startswith("data:"):
                        break  # first token out: the connection closes with the block
                else:
                    raise Fail(
                        f"{r['method']} {r['path']}: the stream ended before a data line"
                    )
            return
        resp = ctx.client.request(r["method"], r["path"], **kw)
        if resp.status_code != int(r.get("expect_status", 200)):
            raise Fail(
                f"{r['method']} {r['path']} -> {resp.status_code}: {resp.text[:200]}"
            )

    if p.get("concurrent"):  # all requests at once (rows that share a decode step)
        with concurrent.futures.ThreadPoolExecutor(len(p["request"])) as pool:
            for f in [pool.submit(send, r) for r in p["request"]]:
                f.result()
    else:
        for r in p["request"]:
            send(r)
    if p.get("settle_s"):
        time.sleep(float(p["settle_s"]))
    after = counters(ctx)
    if p.get(
        "absolute"
    ):  # a load-time counter: it was counted before this cell began, so judge the value, not the gain
        before = {}
    need = int(p.get("min", 1))
    bad = []
    for name in p["counters"]:
        gain = after.get(name, 0) - before.get(name, 0)
        if gain < need:
            bad.append(
                f"engagement counter {name!r} rose by {gain} (before {before.get(name, 0)}, after {after.get(name, 0)}), expected at least {need}: the optimization did not run on this path"
            )
    for name in p.get("unchanged", []):
        if after.get(name, 0) != before.get(name, 0):
            bad.append(
                f"engagement counter {name!r} moved ({before.get(name, 0)} -> {after.get(name, 0)}) on a request that must not use it"
            )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={
            "counters": {
                n: {"before": before.get(n, 0), "after": after.get(n, 0)}
                for n in p["counters"]
            }
        }
    )


register("engagement_case", run, validate)
