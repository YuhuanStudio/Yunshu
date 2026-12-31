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

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import base64
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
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


# ── the blocks the plain run skips ────────────────────────────────────────────
# single command lines, so that one unfit line does not hide the others of its block
CLI_LINE = re.compile(
    r"^yunshu (keys (create|list|revoke)|config( set| unset| path)?$|config (set|unset) |model (list|info)|cache (status|gc)\b|"
    r"mcp (add|list|remove)|completion |diagnose bundle|service install .*--dry-run|launch \S+ .*--dry-run|doctor|--version|version)"
)
# which extra model answers a line
KINDS = {
    "speech": re.compile(r"^yunshu (speak|voices)\b"),
    "listen": re.compile(r"^yunshu transcribe\b"),
    "picture": re.compile(r"^(yunshu image\b|curl .*/v1/images/generations)"),
    "ocr": re.compile(r"^yunshu ocr\b"),
    "embed": re.compile(r"^yunshu embed\b"),
    "rerank": re.compile(r"^yunshu rerank\b"),
    "text": re.compile(r"^yunshu (complete|tokenize)\b"),
}


def lines_of(block: Block) -> list[str]:
    """The command lines of a shell block, continuations and multi-line quotes joined."""
    out, pending = [], ""
    for line in block.text.replace("\\\n", " ").split("\n"):
        pending = f"{pending}\n{line}" if pending else line
        try:
            words = shlex.split(pending, comments=True)
        except ValueError:
            continue
        if words:
            out.append(pending.strip())
        pending = ""
    return out


def chosen(pattern: re.Pattern, every: list[Block]) -> list[tuple[str, str]]:
    seen, out = set(), []
    for b in every:
        if b.lang != "bash":
            continue
        for line in lines_of(b):
            plain = re.sub(r"\s+#[^'\"]*$", "", line)
            if (
                pattern.search(plain)
                and plain not in seen
                and not re.search(r"<[a-z]|org/name|[;&|`]|\$\(", plain)
            ):
                seen.add(plain)
                out.append((b.where, plain))
    return out


def run_line(
    where: str, line: str, model: str, port: int, env: dict, work: Path
) -> bool:
    line = re.sub(r"mlx-community/[\w.-]+", model, line)
    line = re.sub(r"(127\.0\.0\.1|localhost):8000", rf"\1:{port}", line)
    line = line.replace("/path/to/models", str(work / "models")).replace(
        "/path/to/dir", str(work / "models")
    )
    if " launch " in line and "--url" not in line:
        line += f" --url http://127.0.0.1:{port}"
    if "/v1/images/" in line:
        line = re.sub(
            r'"model": "[^"]*"', f'"model": "{Path(model).name}"', line
        ).replace("1024x1024", "512x512")
        line = line.replace("curl ", "curl --fail-with-body -sS -o picture.json ", 1)
    ok, said = run_block(Block(where, 0, "bash", line), port, env, work, model)
    print(
        f"{'PASS' if ok else 'FAIL'}  {where}  $ {line.split(chr(10))[0][:90]}  ->  {said[:100]}",
        flush=True,
    )
    return ok


def extra_runs(a, every: list[Block], env: dict, work: Path) -> tuple[int, int]:
    """The command-line blocks and the blocks that need another kind of model. Returns (run, failed)."""
    ran = failed = 0
    cli_env = env | {"HOME": str(work / "cli-home")}
    (work / "cli-home").mkdir()
    (work / "models").mkdir()
    for folder in (
        ".zfunc",
        ".config/fish/completions",
    ):  # the folders the completion lines write into
        (work / "cli-home" / folder).mkdir(parents=True)
    picture = work / "page.png"
    from PIL import Image, ImageDraw

    page = Image.new(
        "RGB", (640, 200), "white"
    )  # something to read, also without a picture model
    ImageDraw.Draw(page).text(
        (40, 80), "Meeting moved to Thursday, room 12", fill="black", font_size=32
    )
    page.save(picture)
    # the text server serves the lines that ask a running server (launch --dry-run, model list --url)
    server = serve(a.model, a.port, env, work / "server.log")
    try:
        for where, line in chosen(CLI_LINE, every):
            ran += 1
            failed += not run_line(where, line, a.model, a.port, cli_env, work)
        for where, line in chosen(KINDS["text"], every):
            ran += 1
            failed += not run_line(where, line, a.model, a.port, env, work)
    finally:
        stop(server)
    # the key examples need a server that asks for a token
    token = env | {
        "HOME": str(work / "token-home"),
        "YUNSHU_AUTH_TOKEN": "docs-examples-token-0123",
    }
    (work / "token-home").mkdir()
    server = serve(a.model, a.port, token, work / "token.log")
    try:
        for b in every:
            if why_skipped(b) == "needs a server with a token":
                ran += 1
                ok, said = run_block(b, a.port, token, work, a.model)
                failed += not ok
                print(
                    f"{'PASS' if ok else 'FAIL'}  {b.where}  (with a token)  {said[:140]}",
                    flush=True,
                )
    finally:
        stop(server)
    for kind in ("speech", "listen", "picture", "ocr", "embed", "rerank"):
        model = getattr(a, kind)
        if not model:
            print(f"NOT RUN  no --{kind} model given", flush=True)
            continue
        try:
            server = serve(model, a.port, env, work / f"{kind}.log")
        except SystemExit as e:
            ran += 1
            failed += 1
            print(f"FAIL  --{kind}: {e}", flush=True)
            continue
        try:
            for where, line in chosen(KINDS[kind], every):
                ran += 1
                failed += not run_line(where, line, model, a.port, env, work)
                if kind == "picture" and (work / "picture.json").exists():
                    data = json.loads((work / "picture.json").read_text())["data"][0][
                        "b64_json"
                    ]
                    (work / "picture.png").write_bytes(base64.b64decode(data))
        finally:
            stop(server)
    return ran, failed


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
            env=_hermetic.server_env(declared=env),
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
        except urllib.error.HTTPError as e:
            # a load that has failed will not come right by waiting
            if re.search(rb'"reason_code": ?"', e.read()):
                break
            time.sleep(2)
        except OSError:
            time.sleep(2)
    said = ""
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health/ready", timeout=5)
    except urllib.error.HTTPError as e:
        said = e.read().decode(errors="replace")[:600]
    except OSError:
        pass
    stop(server)
    faults = [
        x
        for x in log.read_text().splitlines()
        if re.search(r"ERROR|FATAL|Error:|Traceback", x)
    ]
    raise SystemExit(
        f"server not ready: {said}\n"
        + "\n".join(faults[-12:] or log.read_text().splitlines()[-12:])
    )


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
    ap.add_argument(
        "--extra",
        action="store_true",
        help="run the command-line lines and the other-model lines instead",
    )
    for kind in ("speech", "listen", "picture", "ocr", "embed", "rerank"):
        ap.add_argument(
            f"--{kind}",
            help=f"with --extra: a local model directory for the {kind} lines",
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
        env, _ = _hermetic.scrub(home=str(work / "home"))
        env |= {
            "HOME": str(work / "home"),
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "PYTHONPATH": str(ROOT / "python"),
            "HF_HUB_OFFLINE": "1",
            "YUNSHU_GATEWAY_URL": f"http://127.0.0.1:{a.port}",
            "YUNSHU_PORT": str(a.port),
            "NO_PROXY": "127.0.0.1,localhost",
        }
        if a.extra:
            ran, failed = extra_runs(a, every, env, work)
            print(f"{ran - failed} passed, {failed} failed", flush=True)
            return 1 if failed or not ran else 0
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
