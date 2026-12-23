"""One long task per coding agent (Claude Code, Codex, opencode) against a real Yunshu server.

Each agent works in its own scratch repository for many turns of one session (every turn a headless process that
continues the last): a bug to fix, a feature, a picture to read, large logs to search, a compaction, a turn that is
cancelled while the model writes, and going on. A capture proxy records every request; the report says per turn
which requests failed (with the request), the cached tokens, tool calls written as text and empty answers.

    python long_task.py --model /path/to/model --out DIR [--agents claude,codex,opencode]

Run through gpuq only. The server is killed on exit; the agents run in the sandbox of scripts/research/agentic.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import signal
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent

CONTEXT, MAX_OUTPUT = 64000, 8000  # small enough that the log turns force a compaction
TURN_TIMEOUT_S = 420
CANCEL_AFTER_S = 25
# Codex with server-side compaction (B-530): a window small enough that the log turns must compact
REMOTE_CONTEXT = 24000
REMOTE_TURNS = ("fix", "feature", "logs1", "logs2", "recall", "goon")
REMOTE_CAPABILITY = (
    '\n[model_providers.yunshu.capabilities]\nremote_compaction = "v2"\n'
)
STRIPES = ((220, 30, 30), (30, 170, 60), (30, 60, 220))  # red, green, blue
SECRET = "E-7731"

TURNS = [
    dict(
        name="fix",
        prompt="Run `python3 -m unittest -q` in this repository, find why it fails, fix the bug in the source "
        "(not the test), and run the tests again. Say which function was wrong.",
        check="tests",
    ),
    dict(
        name="feature",
        prompt="Add a function `median(values)` to stats.py with a unit test for odd and even lengths, then run "
        "the tests.",
        check="median",
    ),
    dict(
        name="picture",
        prompt="Look at the image pic.png in this directory. It has three vertical stripes. Write their colors, "
        "left to right, one word per line, into colors.txt.",
        image="pic.png",
        check="colors",
    ),
    dict(
        name="logs1",
        prompt="Read logs/a.log completely with your file reading tool, then tell me how many WARN lines it has.",
    ),
    dict(
        name="logs2",
        prompt="Now read logs/b.log and logs/c.log completely. One of the three logs holds a FATAL line with an "
        "error code. Tell me the code.",
        expect=SECRET,
    ),
    dict(name="compact", prompt="/compact", only=("claude",)),
    dict(
        name="recall",
        prompt="Without reading pic.png or the logs again: which function did you fix first, and which colors "
        "were in the picture?",
        expect="red",
    ),
    dict(
        name="cancelled",
        prompt="Write a very detailed tutorial of at least 2000 words about this repository, directly in your "
        "reply, without using any tool.",
        cancel=True,
    ),
    dict(
        name="goon",
        prompt="Never mind the tutorial. Write the number of test cases in this repository into count.txt, then "
        "run the tests once more and report the result.",
        check="count",
    ),
]


def turns_for(agent: str) -> list[dict]:
    return [t for t in TURNS if agent in t.get("only", (agent,))]


def stripes_png(path: Path, width: int = 96, height: int = 48) -> None:
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + b"".join(bytes(STRIPES[x * 3 // width]) for x in range(width))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def make_repo(work: Path) -> None:
    (work / "logs").mkdir(parents=True, exist_ok=True)
    (work / "stats.py").write_text(
        "def mean(values):\n    return sum(values) / (len(values) - 1)\n\n\n"
        "def span(values):\n    return max(values) - min(values)\n"
    )
    (work / "test_stats.py").write_text(
        "import unittest\n\nimport stats\n\n\nclass T(unittest.TestCase):\n"
        "    def test_mean(self):\n        self.assertEqual(stats.mean([2, 4, 6]), 4)\n\n"
        "    def test_span(self):\n        self.assertEqual(stats.span([2, 9]), 7)\n"
    )
    for n, name in enumerate("abc"):
        lines = []
        for i in range(420):
            level = "WARN" if i % 37 == 5 else "INFO"
            lines.append(
                f"2026-12-23T10:{i // 60:02d}:{i % 60:02d} {level} worker-{(i * 7 + n) % 13} "
                f"batch {i * 31 + n} done in {(i * 17) % 900} ms"
            )
        if name == "c":
            lines[301] = f"2026-12-23T10:05:01 FATAL worker-3 gave up, code {SECRET}"
        (work / "logs" / f"{name}.log").write_text("\n".join(lines) + "\n")
    stripes_png(work / "pic.png")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"]):
        subprocess.run(cmd, cwd=work, check=True)


def check_work(kind: str | None, work: Path) -> str:
    """'' when the repository shows the turn did its job, else what is missing."""
    if kind is None:
        return ""
    if kind == "colors":
        f = work / "colors.txt"
        got = f.read_text().lower().split() if f.is_file() else None
        return "" if got == ["red", "green", "blue"] else f"colors.txt={got}"
    if kind == "count":
        f = work / "count.txt"
        got = f.read_text().strip() if f.is_file() else None
        if not (got and any(ch.isdigit() for ch in got)):
            return f"count.txt={got!r}"
    if kind == "median" and "def median" not in (work / "stats.py").read_text(
        errors="replace"
    ):
        return "stats.py has no median"
    p = subprocess.run(
        [sys.executable, "-m", "unittest", "-q"],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return "" if p.returncode == 0 else f"unittest rc={p.returncode}"


def continued(
    agent: str, cmd: list[str], turn: dict, first: bool, work: Path
) -> list[str]:
    """The CLI command of one turn, from the launcher's first-turn command (prompt is its last word, or -p's)."""
    cmd = list(cmd)
    image = str(work / turn["image"]) if turn.get("image") else None
    if agent == "claude":
        cmd[cmd.index("-p") + 1] = turn["prompt"]
        return cmd if first else [*cmd, "--continue"]
    cmd[-1] = turn["prompt"]
    if agent == "opencode":
        # the message comes before --file, which takes every word after it
        more = [] if first else ["--continue"]
        return [*cmd[:-1], *more, cmd[-1], *(["--file", image] if image else [])]
    cmd = [c for c in cmd if c != "--ephemeral"]
    head, prompt = cmd[:-1], cmd[-1]
    if image:
        head.append(f"--image={image}")
    return [*head, prompt] if first else [*head, "resume", "--last", prompt]


def _events(body: str):
    for line in body.splitlines():
        if line.startswith("data:") and line.strip() != "data: [DONE]":
            with contextlib.suppress(ValueError):
                d = json.loads(line[5:])
                if isinstance(d, dict):
                    yield d


def usage_of(body: str) -> tuple[int | None, int | None]:
    """(prompt tokens, cached tokens) of a chat / Messages / Responses reply; the full prompt, cache included."""
    docs = list(_events(body))
    if not docs:
        with contextlib.suppress(ValueError):
            docs = [json.loads(body)]
    total = cached = None
    for d in docs:
        if not isinstance(d, dict):
            continue
        for u in (
            d.get("usage"),
            (d.get("message") or {}).get("usage")
            if isinstance(d.get("message"), dict)
            else None,
            (d.get("response") or {}).get("usage")
            if isinstance(d.get("response"), dict)
            else None,
        ):
            if not u:
                continue
            if "prompt_tokens" in u:  # chat
                total = u["prompt_tokens"]
                cached = (u.get("prompt_tokens_details") or {}).get(
                    "cached_tokens", cached
                )
            elif "input_tokens_details" in u:  # responses
                total = u.get("input_tokens")
                cached = u["input_tokens_details"].get("cached_tokens")
            elif "cache_read_input_tokens" in u or "input_tokens" in u:  # messages
                if "input_tokens" in u:
                    cached = u.get("cache_read_input_tokens", cached or 0)
                    total = (
                        u["input_tokens"]
                        + (cached or 0)
                        + (u.get("cache_creation_input_tokens") or 0)
                    ) or total
    return total, cached


def stream_error(body: str) -> str:
    for d in _events(body):
        if d.get("type") in ("error", "response.failed") or (
            d.get("error") and "choices" not in d
        ):
            return json.dumps(d)[:400]
    return ""


def request_row(rec: dict) -> dict:
    """One captured request, judged. ``failed`` says why (an abort by the client is not a failure)."""
    import agent_outcome

    body = rec.get("resp_body") or ""
    req = rec.get("body") if isinstance(rec.get("body"), dict) else {}
    path = rec.get("path", "").split("?")[0]
    status = rec.get("status")
    failed = ""
    if rec.get("proxy_error") and not rec.get("client_aborted"):
        failed = rec["proxy_error"]
    elif status is not None and status >= 400:
        failed = f"HTTP {status}: {body[:300]}"
    else:
        failed = stream_error(body)
    generation = rec.get("method") == "POST" and path.endswith(
        ("/messages", "/responses", "/chat/completions", "/responses/compact")
    )
    j = (
        agent_outcome.joined(body)
        if generation
        else dict(visible="", reasoning="", finish=None)
    )
    as_text = generation and any(
        m in j["visible"] or m in j["reasoning"] for m in agent_outcome.MARKUP
    )
    empty = bool(
        generation
        and not failed
        and not rec.get("client_aborted")
        and not path.endswith("/compact")
        and not has_trigger(req)
        and req.get("stream")
        and not j["visible"].strip()
        and not agent_outcome.response_has_tool_call(body)
    )
    total, cached = usage_of(body) if generation else (None, None)
    return dict(
        t=rec.get("t"),
        method=rec.get("method"),
        path=path,
        status=status,
        secs=rec.get("secs"),
        generation=generation,
        failed=failed,
        aborted=bool(rec.get("client_aborted")),
        call_as_text=as_text,
        empty_reply=empty,
        finish=j["finish"],
        prompt_tokens=total,
        cached_tokens=cached,
        visible=j["visible"][-300:],
        compaction=has_trigger(req),
    )


def turn_report(name: str, rows: list[dict]) -> dict:
    gen = [r for r in rows if r["generation"]]
    return dict(
        turn=name,
        requests=len(rows),
        generations=len(gen),
        prompt_tokens=[r["prompt_tokens"] for r in gen],
        cached_tokens=[r["cached_tokens"] for r in gen],
        failed=[
            f"{r['method']} {r['path']}: {r['failed']}" for r in rows if r["failed"]
        ],
        aborted=sum(r["aborted"] for r in gen),
        call_as_text=sum(r["call_as_text"] for r in gen),
        empty_replies=sum(r["empty_reply"] for r in gen),
        compactions=sum(r["compaction"] and not r["failed"] for r in gen),
    )


def read_new(log: Path, seen: int) -> tuple[list[dict], int]:
    if not log.is_file():
        return [], seen
    lines = log.read_text().splitlines()
    return [json.loads(x) for x in lines[seen:]], len(lines)


def run_turn(cmd, env, cwd, cancel: bool):
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        so, se = proc.communicate(timeout=CANCEL_AFTER_S if cancel else TURN_TIMEOUT_S)
        note = "finished before the cancel" if cancel else ""
    except subprocess.TimeoutExpired:
        note = "cancelled" if cancel else "TIMEOUT"
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGINT)
        try:
            so, se = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            so, se = proc.communicate()
            note += " (ignored SIGINT)"
    return proc.returncode, so, se, note


# the remote arm has no picture turn
REMOTE_RECALL = dict(
    name="recall",
    prompt="Without reading the files again: which function did you fix first, and which did you add?",
    expect="median",
)


def remote_turns() -> list[dict]:
    return [
        REMOTE_RECALL if t["name"] == "recall" else t
        for t in turns_for("codex")
        if t["name"] in REMOTE_TURNS
    ]


def remote_compaction(config: Path) -> None:
    """Make Codex ask this provider to compact (``compaction_trigger``) instead of doing it itself."""
    config.write_text(config.read_text() + REMOTE_CAPABILITY)


def has_trigger(req: dict) -> bool:
    items = req.get("input")
    return isinstance(items, list) and any(
        isinstance(i, dict) and i.get("type") == "compaction_trigger" for i in items
    )


def compacted(results: list[dict]) -> bool:
    return any(t.get("compactions") for r in results for t in r["turns"])


def pick(turns: list[dict], only: str) -> list[dict]:
    """The turns named in ``only`` (comma separated; empty: all), in the task's order."""
    names = [n for n in only.split(",") if n]
    unknown = set(names) - {t["name"] for t in TURNS}
    if unknown:
        raise ValueError(f"unknown turns {sorted(unknown)}")
    return [t for t in turns if not names or t["name"] in names]


def run_name(agent: str, out: Path) -> str:
    """One directory per job and phase: the sessions of an earlier job must not be continued."""
    return f"long_{agent}_{out.parent.name}_{out.name}"


def run_agent(
    agent,
    srv,
    info,
    out: Path,
    deadline: float,
    proxy_port: int,
    limit: int,
    remote: bool,
    only: str = "",
) -> dict:
    import agents
    import census
    from capture_proxy import CaptureProxy
    from e2e_agents import apply_launch_config, final_text

    run = census.BUILD / "runs" / run_name(agent, out)
    work = census.BUILD / "work" / run_name(agent, out)
    run.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=False)
    make_repo(work)
    log = run / "requests.jsonl"
    proxy = CaptureProxy(srv.url, log, proxy_port)
    home = run / "home"
    context = REMOTE_CONTEXT if remote else CONTEXT
    build = {
        "claude": agents._claude,
        "codex": agents._codex,
        "opencode": agents._opencode,
    }[agent]
    launch = build(
        agents.base_env(home),
        home,
        work,
        proxy.url,
        srv.model_id,
        "PROMPT",
        context,
        MAX_OUTPUT,
    )
    apply_launch_config(agent, launch, info, run, srv.model_id)
    if remote:
        remote_compaction(home / ".codex" / "config.toml")
    turns, seen, first = [], 0, True
    try:
        todo = pick(remote_turns() if remote else turns_for(agent), only)
        for turn in todo[:limit]:
            if time.time() > deadline:
                turns.append(dict(turn=turn["name"], skipped="job budget"))
                continue
            cmd = continued(agent, launch.cmd, turn, first, work)
            cmd = agents.wrap_srt(
                cmd, run / "srt-settings.json", [run, work], proxy.port
            )
            t0 = time.time()
            rc, so, se, note = run_turn(
                cmd, launch.env, launch.cwd, turn.get("cancel", False)
            )
            time.sleep(3)  # the proxy writes a record when its request ends
            recs, seen = read_new(log, seen)
            rep = turn_report(turn["name"], [request_row(r) for r in recs])
            answer = final_text(agent, so)
            missing = check_work(turn.get("check"), work)
            if turn.get("expect") and turn["expect"].lower() not in answer.lower():
                missing = missing or f"answer lacks {turn['expect']!r}"
            rep.update(
                rc=rc,
                secs=round(time.time() - t0, 1),
                note=note,
                missing=missing,
                answer=answer[-300:],
                stderr=se[-600:],
            )
            turns.append(rep)
            (run / f"{turn['name']}.stdout").write_text(so)
            (run / f"{turn['name']}.stderr").write_text(se)
            print(
                json.dumps(
                    {agent: {k: rep[k] for k in rep if k not in ("stderr", "answer")}}
                ),
                flush=True,
            )
            if first and not rep["generations"]:
                raise RuntimeError(
                    f"{agent}: the first turn sent no generation request: {se[-800:]}"
                )
            first = False
    finally:
        proxy.stop()
    return dict(
        agent=agent,
        version=agents.agent_version(agent),
        run=str(run),
        work=str(work),
        turns=turns,
    )


DRY_TURNS = 3  # a first turn, a continued one, a continued one with the picture


class FakeServer:
    """The fake model server of scripts/research/agentic behind the Server interface."""

    ready_s, model_id = 0.0, "fake-model"

    def __init__(self, port: int):
        self.port, self.url = port, f"http://127.0.0.1:{port}"

    def start(self):
        import fake_server

        self.fake = fake_server.Fake(port=self.port)

    def kill(self):
        if fake := getattr(self, "fake", None):
            fake.stop()


def dry_problems(results: list[dict]) -> list[str]:
    return [
        f"{r['agent']} {t['turn']}: rc={t.get('rc')} generations={t.get('generations')} {t.get('note')} "
        f"{t.get('stderr', '')[-300:]}"
        for r in results
        for t in r["turns"]
        if t.get("rc") != 0 or not t.get("generations")
    ]


def dry_passed(results: list[dict]) -> list[str]:
    return [r["agent"] for r in results if r["turns"] and not dry_problems([r])]


def main(argv=None) -> int:
    sys.path.insert(0, str(HERE.parents[2] / "python"))
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent / "agentic"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--agents", default="claude,codex,opencode")
    ap.add_argument("--budget-min", type=float, default=36)
    ap.add_argument(
        "--dry",
        action="store_true",
        help="no model: a fake server, the first turns only; checks that each CLI starts and continues",
    )
    ap.add_argument(
        "--turns", default="", help="only these turns, e.g. fix,cancelled,goon"
    )
    ap.add_argument(
        "--remote-compaction",
        action="store_true",
        help="Codex only, small window: fails unless it sent a compaction_trigger that was answered",
    )
    a = ap.parse_args(argv)
    if a.remote_compaction:
        a.agents = "codex"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.budget_min * 60

    os.environ.setdefault("AGENTIC_PORT_LO", "18990")
    os.environ.setdefault("AGENTIC_PORT_HI", "18998")
    import httpx
    import servers

    from yunshu_cli.integrations.agent_config import ModelInfo

    port, proxy_port = servers.free_ports(2)
    if a.dry:
        srv = FakeServer(port)
    else:
        srv = servers.Server("yunshu", a.model, port, out / "server.log")
    results, broken = [], []
    try:
        srv.start()
        print(f"server ready {srv.url} {srv.model_id} {srv.ready_s:.0f}s", flush=True)
        card = next(
            m
            for m in httpx.get(srv.url + "/v1/models").json()["data"]
            if m["id"] == srv.model_id
        )
        info = dataclasses.replace(
            ModelInfo.from_models_item(card),
            context=REMOTE_CONTEXT if a.remote_compaction else CONTEXT,
            max_output=MAX_OUTPUT,
        )
        for agent in a.agents.split(","):
            try:
                results.append(
                    run_agent(
                        agent,
                        srv,
                        info,
                        out,
                        deadline,
                        proxy_port,
                        DRY_TURNS if a.dry else len(TURNS),
                        a.remote_compaction,
                        a.turns,
                    )
                )
            except (
                Exception
            ) as e:  # one client's harness failure must not hide the others
                broken.append(f"{agent}: {type(e).__name__}: {e}")
                print("BROKEN", broken[-1], flush=True)
            (out / "results.json").write_text(
                json.dumps(dict(results=results, broken=broken), indent=1)
            )
    finally:
        srv.kill()
    if a.dry:  # a client that fails here is left out of the real run; the others go on
        problems = dry_problems(results)
        print("dry problems:", broken + problems, flush=True)
        ok = dry_passed(results)
        (out / "agents_ok").write_text(",".join(ok))
        return 0 if ok else 1
    if a.remote_compaction and not compacted(results):
        print("no compaction_trigger was sent and answered", flush=True)
        return 1
    return 1 if broken or not results else 0


if __name__ == "__main__":
    sys.exit(main())
