"""B-630: the first token of a short interactive chat while a background agent turn runs at a long context.

``--tree`` serves that tree's code on ``--port``. A background loop (``X-Yunshu-Class: background``) keeps one
conversation of ``--context`` words going, each turn adding the last reply and a new message; beside it
``--chats`` short chats are sent at random times and their time to the first token is measured. ``--hog`` adds a
second process that keeps the GPU busy (a job that is not paused)."""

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
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

WORDS = (  # noqa: SIM905
    "river stone cloud garden window paper engine harbor forest letter signal bridge "
    "market pencil orbit candle meadow ticket hammer silver copper valley island lantern"
).split()


def words(n: int, seed: int) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def summary(ttfts: list[float]) -> dict:
    """Milliseconds: median, p90 and worst of the measured first-token times (seconds in)."""
    if not ttfts:
        return {"n": 0}
    s = sorted(ttfts)
    return {
        "n": len(s),
        "median_ms": round(statistics.median(s) * 1e3),
        "p90_ms": round(s[min(len(s) - 1, int(len(s) * 0.9))] * 1e3),
        "worst_ms": round(s[-1] * 1e3),
    }


def _request(url: str, body: dict, background: bool):
    head = {"Content-Type": "application/json"}
    if background:
        head["X-Yunshu-Class"] = "background"
    req = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), head
    )
    return urllib.request.urlopen(req, timeout=1800)


def chat(url: str, model: str, text: str, max_tokens: int = 30) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    ttft, out, stats = None, [], {}
    with _request(url, body, False) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            stats = d.get("x_yunshu") or stats
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    ttft = ttft or time.perf_counter() - t0
                    out.append(piece)
    if ttft is None:
        raise RuntimeError("a chat gave no text")
    return {"ttft": ttft, "text": "".join(out), "stats": stats}


class Agent(threading.Thread):
    """The background conversation: turn after turn until ``stop``."""

    def __init__(self, url: str, model: str, context: int, max_tokens: int):
        super().__init__(daemon=True)
        self.url, self.model, self.max_tokens = url, model, max_tokens
        self.messages = [{"role": "user", "content": words(context, 1)}]
        self.stop, self.warm = threading.Event(), threading.Event()
        self.turns: list[dict] = []
        self.error: str | None = None

    def run(self) -> None:
        turn = 0
        try:
            while not self.stop.is_set():
                body = {
                    "model": self.model,
                    "messages": self.messages,
                    "max_tokens": self.max_tokens,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                with _request(self.url, body, True) as resp:
                    d = json.load(resp)
                text = d["choices"][0]["message"].get("content") or ""
                usage = d.get("usage") or {}
                self.turns.append(
                    {
                        "s": round(time.perf_counter() - t0, 2),
                        "prompt": usage.get("prompt_tokens"),
                        "cached": (usage.get("prompt_tokens_details") or {}).get(
                            "cached_tokens"
                        ),
                        "sha": hashlib.sha256(text.encode()).hexdigest()[:12],
                    }
                )
                turn += 1
                extra = 40 + (turn * 137) % 450  # a suffix of 50 to 600 tokens
                self.messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": words(extra, 100 + turn)},
                ]
                self.warm.set()
        except Exception as exc:  # the main thread fails the run
            self.error = repr(exc)
            self.warm.set()


def hog() -> None:
    """GPU work in pieces of a few hundred milliseconds, like a job's prefill steps."""
    import mlx.core as mx

    a = mx.random.normal((8192, 8192))
    while True:
        t0 = time.perf_counter()
        mx.eval(a @ a @ a @ a)
        print(f"hog piece {time.perf_counter() - t0:.3f}s", flush=True)


def lease(url: str, pid: int) -> dict:
    """Make the hog a job of the server's ledger, as gpuq does: the server stops it while somebody is served."""
    body = {"label": "b630-hog", "bytes": 1_000_000_000, "pid": pid, "gpu": True}
    req = urllib.request.Request(
        url + "/v1/yunshu/leases",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def serve(
    tree: str,
    model: str,
    port: int,
    out: str,
    recent_s: float | None = None,
):
    home = tempfile.mkdtemp(prefix="b630-", dir=out)
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_HOME=home,
        YUNSHU_SERVE_LOG="1",
        YUNSHU_SERVE_LOG_DIR=out,
    )
    log = open(os.path.join(out, "server.log"), "w")  # noqa: SIM115
    args = ["serve", "-m", model, "-p", str(port)]
    argv = [sys.executable, "-m", "yunshu_cli", *args]
    patches = []
    if recent_s is not None:
        # "somebody was here lately" cut short, so a break need not be ten minutes
        patches.append(
            "from yunshu_engine.serving.work_scheduler import Policy; "
            f"Policy.BACKGROUND_RECENT_S = {float(recent_s)}"
        )
    if patches:
        code = "; ".join(
            ["import sys", *patches, "from yunshu_cli import main"]
            + ["sys.argv = ['yunshu', *sys.argv[1:]]; main()"]
        )
        argv = [sys.executable, "-c", code, *args]
    proc = subprocess.Popen(
        argv, cwd=tree, env=_hermetic.server_env(declared=env), stdout=log, stderr=log
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        if proc.poll() is not None:
            raise SystemExit(f"the server ended (rc {proc.returncode}); see server.log")
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return proc, url
        except OSError:
            time.sleep(1)
    proc.kill()
    raise SystemExit("the server did not start")


def chats(url: str, name: str, n: int, gap: tuple[float, float], seed: int) -> list:
    r = random.Random(seed)
    rows = []
    for i in range(n):
        time.sleep(r.uniform(*gap))
        ask = f"Question {seed}-{i}: name one thing you find near a {r.choice(WORDS)}."
        rows.append(chat(url, name, ask))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hog-only", action="store_true")
    p.add_argument("--tree")
    p.add_argument("--model")
    p.add_argument("--out")
    p.add_argument("--port", type=int, default=18993)
    p.add_argument("--context", type=int, default=190_000)
    p.add_argument("--chats", type=int, default=40)
    p.add_argument("--gap", type=float, nargs=2, default=(1.0, 8.0))
    p.add_argument("--reply", type=int, default=200)
    p.add_argument("--hog", action="store_true")
    p.add_argument("--nobody-s", type=float, default=0.0)
    p.add_argument("--recent-s", type=float)
    a = p.parse_args()
    if a.hog_only:
        hog()
        return
    os.makedirs(a.out, exist_ok=True)
    name = os.path.basename(a.model.rstrip("/"))
    proc, url = serve(a.tree, a.model, a.port, a.out, a.recent_s)
    side = None
    try:
        chat(url, name, "Warm up: say hello.")
        alone = chats(url, name, min(10, a.chats), (0.5, 1.0), 1)
        agent = Agent(url, name, a.context, a.reply)
        agent.start()
        agent.warm.wait(1800)
        if agent.error or not agent.turns:
            raise SystemExit(f"the background conversation failed: {agent.error}")
        print("first turn", agent.turns[0], flush=True)
        if a.hog:
            with open(os.path.join(a.out, "hog.log"), "w") as hlog:
                side = subprocess.Popen(
                    [sys.executable, __file__, "--hog-only"], stdout=hlog
                )
            print("hog lease", lease(url, side.pid), flush=True)
            time.sleep(40)  # granted, and past the quiet time that continues it
        nobody = None
        if a.nobody_s:
            done, t0 = len(agent.turns), time.perf_counter()
            time.sleep(a.nobody_s)
            nobody = (len(agent.turns) - done) / (time.perf_counter() - t0) * 60
            print(
                f"background turns a minute with nobody there: {nobody:.2f}", flush=True
            )
        before = len(agent.turns)
        beside = chats(url, name, a.chats, tuple(a.gap), 2)
        if agent.error:
            raise SystemExit(f"the background conversation failed: {agent.error}")
        agent.stop.set()
        turns = agent.turns
        result = {
            "tree": a.tree,
            "model": name,
            "context": a.context,
            "hog": a.hog,
            "alone": summary([c["ttft"] for c in alone]),
            "beside": summary([c["ttft"] for c in beside]),
            "nobody_turns_per_min": nobody,
            "background_turns": len(turns) - before,
            "background_turn_s": round(
                statistics.median(t["s"] for t in turns[1:] or turns), 2
            ),
            "turns": turns,
            "chat_sha": hashlib.sha256(
                "\0".join(c["text"] for c in alone + beside).encode()
            ).hexdigest()[:12],
            "ttft_ms": [round(c["ttft"] * 1e3) for c in beside],
            "queue_wait_ms": [c["stats"].get("queue_wait_ms") for c in beside],
        }
        with open(os.path.join(a.out, "result.json"), "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps({k: v for k, v in result.items() if k not in ("turns",)}))
    finally:
        if side is not None:
            side.kill()
        proc.kill()  # SIGKILL: a test server is never left behind
        proc.wait()


if __name__ == "__main__":
    main()
