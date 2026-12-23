"""``idle_neighbour``: a big job beside the idle model, then a chat.

The condition for letting jobs outside the server run beside it (the leases, ``yunshu_engine/external_jobs.py``): on
2026-12-23 a job got the idle model's own weights as room, macOS compressed them, and a 37-token chat waited 16.6 s for
its first token. The cell does the same on purpose:

1. two short chats; the second one's first token is the base;
2. ``idle_s`` without a request, past the idle trim, when the weights are not held any more;
3. a process asks the server for a lease of ``job_gb`` and, once granted, fills that much memory and keeps using it;
4. ``settle_s`` later a short chat. Its first token has to come within ``ttft_s``.

A lease that is not granted within ``grant_s`` passes too: the server knew that the job does not fit. The evidence says
which of the two it was, so a run that never started the job is not taken for proof of the other.

    [cell.job_beside_idle_model]
    kind = "idle_neighbour"
    by_name = true  # a session declares its model's memory, not 40 GB more: it runs only when asked for by its id
    job_gb = 40
"""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Any

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w

KNOBS = {
    "job_gb": 40.0,
    "idle_s": 40.0,
    "grant_s": 90.0,
    "settle_s": 60.0,
    "ttft_s": 1.0,
}
# every page differs from its neighbours and none compresses; the loop keeps the pages in use, as a real job does
_JOB = """
import mmap, os, sys, time
size, block = int(sys.argv[1]), os.urandom(64 << 20)
sys.stdin.readline()
memory = mmap.mmap(-1, size)
for at in range(0, size, len(block)):
    memory[at : at + len(block)] = block[: size - at]
print("full", flush=True)
while True:
    memory[:: 1 << 14]
    time.sleep(5)
"""
_LEASES = "/v1/yunshu/leases"


def validate(cell: Cell) -> None:
    for name in KNOBS:
        value = cell.params.get(name, KNOBS[name])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"idle_neighbour: {name} must be a number > 0")


def judge(
    base_s: float | None, granted: bool, ttft_s: float | None, bound_s: float
) -> tuple[str, list[str]]:
    if base_s is None:
        return "INCONCLUSIVE", ["the chat before the job gave no first token"]
    if base_s > bound_s:
        return "INCONCLUSIVE", [
            f"the first token takes {base_s:.2f} s without any job: the bound of {bound_s:g} s says nothing here"
        ]
    if not granted:
        return "PASS", []
    if ttft_s is None:
        return "FAIL", ["the chat beside the job gave no first token"]
    if ttft_s > bound_s:
        return "FAIL", [
            f"first token {ttft_s:.2f} s beside the job (bound {bound_s:g} s, {base_s:.2f} s without it)"
        ]
    return "PASS", []


def _chat(ctx: Ctx, text: str) -> float | None:
    body = {
        "messages": w.messages(text),
        "max_tokens": 24,
        "temperature": 0,
        **w.thinking_off(w.card(ctx)),
    }
    return w.chat(ctx, body, stream=True).ttft_s


def _compressed(ctx: Ctx) -> int | None:
    process = ctx.client.get("/v1/yunshu/memory").json().get("process") or {}
    value = process.get("compressed_bytes")
    return int(value) if value is not None else None


def _lease(ctx: Ctx, pid: int, size: int, within: float) -> dict[str, Any]:
    r = ctx.client.post(
        _LEASES, json={"label": "idle neighbour", "bytes": size, "pid": pid}
    )
    if r.status_code == 400 and "never fits" in r.text:
        return {"id": None, "state": "refused", "reason": r.text[:200]}
    if r.status_code != 201:
        raise Fail(f"POST {_LEASES} -> {r.status_code}: {r.text[:200]}")
    lease: dict[str, Any] = r.json()
    end = time.monotonic() + within
    while lease["state"] == "queued" and time.monotonic() < end:
        time.sleep(1)
        lease = ctx.client.get(f"{_LEASES}/{lease['id']}").json()
    return lease


def run(cell: Cell, ctx: Ctx) -> Outcome:
    k = {name: float(cell.params.get(name, v)) for name, v in KNOBS.items()}
    size = int(k["job_gb"] * 1e9)
    _chat(ctx, "Say hello.")
    base = _chat(ctx, "Name three colours.")
    time.sleep(k["idle_s"])
    before = _compressed(ctx)
    job = subprocess.Popen(
        [sys.executable, "-c", _JOB, str(size)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    lease: dict[str, Any] = {}
    ttft = again = after = None
    try:
        lease = _lease(ctx, job.pid, size, k["grant_s"])
        granted = lease["state"] == "granted"
        if granted:
            assert job.stdin is not None and job.stdout is not None
            job.stdin.write("go\n")
            job.stdin.flush()
            if job.stdout.readline().strip() != "full":
                raise Fail("the job ended before it had its memory")
            time.sleep(k["settle_s"])
            after = _compressed(ctx)
            ttft = _chat(ctx, "Name three animals.")
            again = _chat(ctx, "Name three rivers.")
            state = ctx.client.get(f"{_LEASES}/{lease['id']}").json()
            lease = {**lease, "after": state["state"], "used": state["used_bytes"]}
    finally:
        job.kill()
        job.wait(30)
        if lease.get("id"):
            ctx.client.delete(f"{_LEASES}/{lease['id']}")
    status, reasons = judge(base, granted, ttft, k["ttft_s"])
    metrics = [
        {"name": name, "value": round(value * 1000, 1), "unit": "ms"}
        for name, value in (
            ("ttft_idle", base),
            ("ttft_beside_job", ttft),
            ("ttft_beside_job_second", again),
        )
        if value is not None
    ]
    return Outcome(
        status,
        reasons,
        metrics,
        {
            "job_started": granted,
            "lease": {
                x: lease.get(x) for x in ("state", "reason", "bytes", "after", "used")
            },
            "server_compressed_bytes": [before, after],
        },
    )


register("idle_neighbour", run, validate)
