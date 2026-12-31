#!/usr/bin/env python3
"""Drive one embedded-agent session end to end through the console's own HTTP surface.

Starts the console app in this process on a free loopback port, pointed at an engine you started yourself (never
production), creates a session on a scratch project, sends one prompt, answers every approval, and prints the event
transcript. CPU only: the model runs in the engine process.

    scripts/dev/agent_e2e.py --harness opencode --engine http://127.0.0.1:PORT --token-file engine.token \
        --project /path/inside/roots --prompt "Create hello.py that prints hello, then run it"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def run(args: argparse.Namespace) -> int:
    token = Path(args.token_file).read_text().strip() if args.token_file else ""
    project = Path(args.project).resolve()
    os.environ["YUNSHU_AGENT_ROOTS"] = str(project.parent)
    if token:
        os.environ["YUNSHU_AUTH_TOKEN"] = token
    from yunshu_console.app import create_app

    app = create_app(args.engine, poll=False, engine_token=token or None)
    port = args.port or free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    base = f"http://127.0.0.1:{port}"
    print(f"console on {base}", flush=True)
    headers = {"authorization": f"Bearer {token}"} if token else {}
    log = open(args.log, "w") if args.log else None  # noqa: SIM115 - closed at the end of the run
    code = 1
    async with httpx.AsyncClient(base_url=base, headers=headers, timeout=None) as c:
        # The engine may be paused by gpuq while production serves: wait for it instead of failing.
        for _ in range(240):
            try:
                r = await httpx.AsyncClient(timeout=8).get(
                    f"{args.engine}/v1/models", headers=headers
                )
                if r.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(5)
        det = (await c.get("/v1/yunshu/agent/harnesses")).json()["data"]
        print(
            "harnesses:",
            [(d["harness"], d["installed"], d["version"]) for d in det],
            flush=True,
        )
        made = await c.post(
            "/v1/yunshu/agent/sessions",
            json={
                "harness": args.harness,
                "project": str(project),
                "model": args.model,
                "auto_approve_edits": args.auto_edits,
            },
        )
        if made.status_code != 200:
            print("create failed:", made.status_code, made.text)
            return 2
        sid = made.json()["id"]
        approve = {"x-yunshu-approval-secret": made.json()["approval_secret"]}
        print("session", sid, flush=True)
        await c.post(
            f"/v1/yunshu/agent/sessions/{sid}/messages", json={"text": args.prompt}
        )
        started = time.time()
        answered = 0
        text_parts: dict[str, str] = {}
        async with c.stream("GET", f"/v1/yunshu/agent/sessions/{sid}/events") as r:
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                ev = json.loads(line[5:])
                if log:
                    log.write(json.dumps(ev) + "\n")
                    log.flush()
                t = ev["type"]
                if t in ("text", "reasoning"):
                    text_parts[ev["id"]] = text_parts.get(ev["id"], "") + ev["delta"]
                    continue
                if t == "tool":
                    print(
                        f"  tool {ev['name']} {ev['status']} {ev.get('title') or ''}"[
                            :160
                        ],
                        flush=True,
                    )
                elif t == "approval":
                    print(f"  APPROVAL {ev['kind']}: {ev['title']}"[:160], flush=True)
                    if answered < args.max_approvals:
                        a = await c.post(
                            f"/v1/yunshu/agent/sessions/{sid}/approvals/{ev['id']}",
                            json={"decision": "once"},
                            headers=approve,
                        )
                        answered += 1
                        print("   answered once:", a.status_code, flush=True)
                elif t == "status":
                    print("  status", ev["state"], flush=True)
                    if ev["state"] in ("error", "closed") or (
                        ev["state"] == "idle"
                        and ev["seq"] > 4
                        and time.time() - started > 1
                    ):
                        break
                elif t == "error":
                    print("  ERROR", ev["message"], flush=True)
                if time.time() - started > args.timeout:
                    print("timeout")
                    break
        state = (await c.get(f"/v1/yunshu/agent/sessions/{sid}")).json()
        print(
            f"stream ended; session state={state['state']} error={state['error']} events={state['events']} after {time.time() - started:.0f}s"
        )
        for pid, body in text_parts.items():
            print(f"[{pid[-6:]}] {body.strip()[:400]}")
        code = 0
        await c.delete(f"/v1/yunshu/agent/sessions/{sid}")
    server.should_exit = True
    thread.join(10)
    if log:
        log.close()
    return code


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default="opencode")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--token-file")
    ap.add_argument("--project", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--model")
    ap.add_argument("--auto-edits", action="store_true")
    ap.add_argument("--max-approvals", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--port", type=int)
    ap.add_argument("--log")
    sys.exit(asyncio.run(run(ap.parse_args())))
