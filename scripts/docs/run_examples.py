"""Run the request examples of the user documentation against a real server.

    python scripts/docs/run_examples.py --list                 # what would run and what is skipped, and why
    python scripts/docs/run_examples.py --model DIR            # inside a GPU queue job: serve DIR and run them

Every ``bash`` and ``python`` block of the English user pages (README, introduction, getting started, guides, engine)
that talks to a server is taken. A block runs only when every command in it is on the allow list below; anything that
installs, downloads, starts a server, changes the machine or needs a model of another kind is reported as skipped with
that reason. The server runs with a temporary HOME and offline, on a port of the test range, and is always stopped.
Exit 1 on any failure, and also when nothing ran.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = ("README.md", "frontend/docs/index.mdx")
PAGE_DIRS = (
    "frontend/docs/getting-started",
    "frontend/docs/guides",
    "frontend/docs/engine",
)
FENCE = re.compile(r"^```(bash|sh|python)\b[^\n]*\n(.*?)^```", re.M | re.S)
TALKS = re.compile(r"(127\.0\.0\.1|localhost):8000|^\s*yunshu ", re.M)
# (pattern, why a block holding it does not run)
SKIP = (
    (r"\b(uv tool|uv sync|pip install|brew |npm |git clone)", "installs software"),
    (
        r"yunshu (serve|service|console|launch|top|chat|setup)\b|^\s*open ",
        "starts or drives a long-running program",
    ),
    (
        r"yunshu (pull|prepare|tune)\b|hf download|convert_minicpm",
        "downloads or converts a model",
    ),
    (
        r"yunshu (keys|mcp|config set|config unset|model (load|unload|rm)|cache gc)\b",
        "changes the machine or the server",
    ),
    (r"\b(rm|tailscale|caddy|sudo|launchctl|pbpaste)\b", "changes the machine"),
    (
        r"/v1/images|/v1/audio|/v1/ocr|yunshu (speak|transcribe|ocr|image|embed|rerank)|/v1/embeddings|/v1/rerank|"
        r"images\.generate|audio\.|MiniCPM",
        "needs a model of another kind",
    ),
    (
        r"<[a-z-]+>|sk-\.\.\.|\.\.\.\"|/path/to|example\.(com|ts\.net)|mymac",
        "holds a placeholder",
    ),
    (r"YUNSHU_AUTH_TOKEN", "needs a server with a token"),
    (r"tavily|web_search|web_fetch", "would reach out to the web"),
    (r"\$\(|<\(", "substitutes a command"),
    (r"(?:https?|wss?)://(?!127\.0\.0\.1|localhost)", "reaches another machine"),
)
SHELL_OK = {"curl", "yunshu", "export", "echo"}
YUNSHU_OK = {"status", "complete", "doctor", "config", "model", "cache", "version"}


@dataclass
class Block:
    page: str
    line: int
    lang: str
    text: str

    @property
    def where(self) -> str:
        return f"{self.page}:{self.line}"


def pages() -> list[Path]:
    found = [ROOT / name for name in PAGES]
    for folder in PAGE_DIRS:
        found += sorted(
            p for p in (ROOT / folder).glob("*.mdx") if ".zh-" not in p.name
        )
    return [p for p in found if p.is_file()]


def blocks() -> list[Block]:
    out = []
    for page in pages():
        text = page.read_text()
        for m in FENCE.finditer(text):
            body = m[2]
            if TALKS.search(body):
                lang = "python" if m[1] == "python" else "bash"
                out.append(
                    Block(
                        str(page.relative_to(ROOT)),
                        text[: m.start()].count("\n") + 1,
                        lang,
                        body,
                    )
                )
    return out


def commands(script: str) -> list[list[str]]:
    """The simple commands of a shell block. Line by line, so that a comment cannot swallow the next command; a quoted
    string may span lines (lines are joined until they parse)."""
    out: list[list[str]] = []
    pending = ""
    for line in script.replace("\\\n", " ").split("\n"):
        pending = f"{pending}\n{line}" if pending else line
        lexer = shlex.shlex(pending, posix=True, punctuation_chars=";|&")
        lexer.whitespace_split = True
        lexer.commenters = "#"
        try:
            tokens = list(lexer)
        except ValueError:
            continue
        pending = ""
        command: list[str] = []
        for token in [*tokens, ";"]:
            if token and set(token) <= set(";|&"):
                if command:
                    out.append(command)
                command = []
            else:
                command.append(token)
    if pending:
        raise ValueError("unbalanced quotes")
    return out


def why_skipped(block: Block) -> str | None:
    for pattern, why in SKIP:
        if re.search(pattern, block.text, re.M):
            return why
    if block.lang == "python":
        return (
            None
            if re.search(r"(127\.0\.0\.1|localhost):8000", block.text)
            else "does not call the server"
        )
    try:
        parsed = commands(block.text)
    except ValueError as e:
        return f"not parsed as shell ({e})"
    for command in parsed:
        words = [w for w in command if not re.match(r"^[A-Z_]+=", w)]
        if not words:
            continue
        if words[0] not in SHELL_OK and words[0] != "python3":
            return f"runs `{words[0]}`, which is not on the allow list"
        if words[0] == "yunshu":
            sub = next((w for w in words[1:] if not w.startswith("-")), "")
            if sub not in YUNSHU_OK:
                return f"`yunshu {sub}` is not on the allow list"
    return None


def run_block(
    block: Block, port: int, env: dict, work: Path, model: str
) -> tuple[bool, str]:
    text = re.sub(r"(127\.0\.0\.1|localhost):8000", rf"\1:{port}", block.text)
    # an example repository id stands for the model this run serves
    text = re.sub(r"(?<=-m )mlx-community/[\w.-]+", shlex.quote(model), text)
    if block.lang == "python":
        script = work / "block.py"
        script.write_text(text)
        argv = [sys.executable, str(script)]
    else:
        text = re.sub(r"\bcurl ", "curl --fail-with-body -sS ", text).replace(
            "curl --fail-with-body -sS --fail ", "curl --fail-with-body -sS "
        )
        argv = ["bash", "-euo", "pipefail", "-c", text]
    try:
        done = subprocess.run(
            argv, cwd=work, env=env, capture_output=True, text=True, timeout=180
        )
    except subprocess.TimeoutExpired:
        return False, "no answer within 180 s"
    said = (done.stdout + done.stderr).strip()
    if done.returncode:
        return False, f"rc={done.returncode}: {said[-400:]}"
    if re.search(r'^\s*\{\s*"error"', done.stdout):
        return False, f"error body: {said[:400]}"
    return True, said.replace("\n", " ")[:120]


def serve(model: str, port: int, env: dict, log: Path) -> subprocess.Popen:
    with log.open("w") as out:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_cli",
                "serve",
                "-m",
                model,
                "--port",
                str(port),
                "--no-console",
            ],
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if server.poll() is not None:
            break
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health/ready", timeout=2
            ) as r:
                if r.status == 200:
                    return server
        except OSError:
            time.sleep(2)
    stop(server)
    raise SystemExit(f"server not ready; log tail:\n{log.read_text()[-2000:]}")


def stop(server: subprocess.Popen) -> None:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGINT)
        try:
            server.wait(40)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(10)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="a local model directory")
    ap.add_argument("--port", type=int, default=18992, choices=range(18990, 18997))
    ap.add_argument(
        "--list", action="store_true", help="say what would run; start nothing"
    )
    a = ap.parse_args(argv)
    every = blocks()
    plan = [(b, why_skipped(b)) for b in every]
    for b, why in plan:
        if why or a.list:
            print(f"{'SKIP' if why else 'RUN '}  {b.where}  {why or ''}", flush=True)
    runnable = [b for b, why in plan if not why]
    print(
        f"{len(every)} blocks: {len(runnable)} to run, {len(every) - len(runnable)} skipped",
        flush=True,
    )
    if a.list:
        return 0
    if not a.model or not Path(a.model).is_dir():
        ap.error("--model must be a model directory on this Mac")
    failed = 0
    with tempfile.TemporaryDirectory(prefix="docs-examples-") as tmp:
        work = Path(tmp)
        bin_dir = work / "bin"
        bin_dir.mkdir()
        (bin_dir / "yunshu").write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -m yunshu_cli "$@"\n'
        )
        (bin_dir / "yunshu").chmod(0o755)
        (work / "home").mkdir()
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("YUNSHU_", "OPENAI_", "ANTHROPIC_"))
        }
        env |= {
            "HOME": str(work / "home"),
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "PYTHONPATH": str(ROOT / "python"),
            "HF_HUB_OFFLINE": "1",
            "YUNSHU_GATEWAY_URL": f"http://127.0.0.1:{a.port}",
            "YUNSHU_PORT": str(a.port),
            "NO_PROXY": "127.0.0.1,localhost",
        }
        server = serve(a.model, a.port, env, work / "server.log")
        try:
            for b in runnable:
                ok, said = run_block(b, a.port, env, work, a.model)
                failed += not ok
                print(f"{'PASS' if ok else 'FAIL'}  {b.where}  {said}", flush=True)
        finally:
            stop(server)
            if failed:
                shutil.copy(
                    work / "server.log", Path.cwd() / "docs-examples-server.log"
                )
    print(f"{len(runnable) - failed} passed, {failed} failed", flush=True)
    return 1 if failed or not runnable else 0


if __name__ == "__main__":
    raise SystemExit(main())
