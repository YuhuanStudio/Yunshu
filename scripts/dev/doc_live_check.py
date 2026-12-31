#!/usr/bin/env python3
"""Run the quickstart and client snippets of the user-facing docs against a real server (small model).

    scripts/dev/m3run --model /path/to/small-model -- python scripts/dev/doc_live_check.py "$M3_MODELS/<name>"

Starts ``yunshu serve`` on one port in 18990-18998 with the given model (console off), then runs, unchanged apart from
the port: the README OpenAI and Anthropic SDK blocks, the CLIENTS OpenAI / Anthropic blocks and curl block, the
"Checking the server" endpoints, and the ``yunshu`` commands of those docs that talk to a server (``status``,
``models list --url``, ``complete``, ``top --once``, ``launch <tool> --dry-run``). The dry-run output of
``launch codex`` / ``launch opencode`` is parsed as TOML / JSON, and the by-hand Codex and opencode configs of
CLIENTS.md are parsed too. Prints one PASS / FAIL line per check and exits 1 when any fails. Never run it on a
machine that is timing something: it loads a model.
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

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT = int(os.environ.get("DOC_LIVE_PORT", "18991"))
URL = f"http://127.0.0.1:{PORT}"
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail[:200]}", flush=True)


def blocks(doc: str, lang: str) -> list[str]:
    text = (ROOT / doc).read_text(encoding="utf-8")
    return [
        m.group(2)
        for m in re.finditer(r"^```(\w+)[^\n]*\n(.*?)^```", text, re.S | re.M)
        if m.group(1) == lang
    ]


def retarget(code: str) -> str:
    return code.replace("http://127.0.0.1:8000", URL).replace(
        "http://localhost:8000", URL
    )


def run_python(name: str, code: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", retarget(code)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = proc.stdout.strip()
    record(name, proc.returncode == 0 and len(out) > 0, out[:100] or proc.stderr[-200:])


def run_shell(name: str, command: str, env: dict) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["bash", "-c", retarget(command)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    record(
        name, proc.returncode == 0, (proc.stdout.strip() or proc.stderr.strip())[-160:]
    )
    return proc


def get(path: str) -> tuple[int, str]:
    request = urllib.request.Request(URL + path, headers={"X-Yunshu-Internal": "1"})
    with urllib.request.urlopen(request, timeout=30) as resp:
        return resp.status, resp.read().decode()


def main() -> int:
    model = sys.argv[1]
    home = tempfile.mkdtemp(prefix="doc-live-home-")
    env = {
        **_hermetic.scrub()[0],
        "HOME": home,
        "YUNSHU_GATEWAY_URL": URL,
        "NO_COLOR": "1",
        "COLUMNS": "200",
    }
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "-m",
            model,
            "--port",
            str(PORT),
            "--no-console",
        ],
        env=_hermetic.server_env(declared=env),
        stdout=(Path(home) / "server.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(240):
            if server.poll() is not None:
                break
            try:
                if get("/health/ready")[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            record("server ready", False, "timeout")
        ready = server.poll() is None
        record("server ready", ready, f"port {PORT}")
        if not ready:
            print((Path(home) / "server.log").read_text()[-2000:])
            return 1

        py = [
            b
            for b in blocks("README.md", "python")
            if "OpenAI(" in b and "decisions" not in b
        ]
        run_python("README openai sdk", py[0])
        run_python(
            "README anthropic sdk",
            [b for b in blocks("README.md", "python") if "Anthropic(" in b][0],
        )
        for i, b in enumerate(blocks("frontend/docs/guides/clients.mdx", "python")):
            if "ollama" in b:
                continue  # the ollama package is not installed here; the /api routes are covered below
            run_python(f"CLIENTS python block {i}", b)
        for i, b in enumerate(blocks("frontend/docs/guides/clients.mdx", "bash")):
            if b.lstrip().startswith("curl"):
                p = run_shell(f"CLIENTS curl block {i}", b, env)
                record(
                    f"CLIENTS curl block {i} is a chat completion",
                    '"choices"' in p.stdout,
                )

        for path, key in (
            ("/health", "ok"),
            ("/health/ready", ""),
            ("/version", ""),
            ("/v1/models", "data"),
            ("/metrics", ""),
        ):
            try:
                status, body = get(path)
                record(f"endpoint {path}", status == 200 and key in body)
            except Exception as exc:
                record(f"endpoint {path}", False, str(exc))
        req = urllib.request.Request(
            URL + "/api/chat",
            data=json.dumps(
                {
                    "model": "local",
                    "stream": False,
                    "messages": [{"role": "user", "content": "Hello"}],
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            body = json.loads(urllib.request.urlopen(req, timeout=300).read())
            record(
                "ollama /api/chat (CLIENTS Ollama section)",
                bool(body.get("message", {}).get("content")),
            )
        except Exception as exc:
            record("ollama /api/chat (CLIENTS Ollama section)", False, str(exc))

        # The runnable server-talking commands of the docs, verbatim (YUNSHU_GATEWAY_URL points at this server).
        for argv in (
            ["yunshu", "status"],
            ["yunshu", "models", "list", "--url", URL],
            ["yunshu", "complete", "Hello", "--max-tokens", "16"],
            ["yunshu", "top", "--once"],
            ["yunshu", "config"],
            ["yunshu", "cache", "status"],
            ["yunshu", "--json", "doctor", "--no-metal"],
            ["yunshu", "completion", "zsh"],
            ["yunshu", "service", "install", "-m", model, "--dry-run"],
        ):
            cmd = [sys.executable, "-m", "yunshu_cli", *argv[1:]]
            p = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300, env=env
            )
            ok = (
                p.returncode in (0, 1)
                if argv[1:3] == ["--json", "doctor"]
                else p.returncode == 0
            )
            record(
                " ".join(shlex.quote(a) for a in argv[:6]),
                ok,
                (p.stdout.strip() or p.stderr.strip())[-120:],
            )

        dry: dict[str, str] = {}
        for tool in ("claude", "codex", "opencode"):
            p = subprocess.run(
                [sys.executable, "-m", "yunshu_cli", "launch", tool, "--dry-run"],
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
            )
            dry[tool] = p.stdout
            record(
                f"yunshu launch {tool} --dry-run",
                p.returncode == 0 and len(p.stdout) > 40,
                p.stdout[:80].replace("\n", " "),
            )
        record(
            "launch claude sets ANTHROPIC_BASE_URL without /v1",
            f"ANTHROPIC_BASE_URL={URL}\n" in dry["claude"] + "\n",
        )
        toml_text = dry["codex"].split("\n# ", 1)[0].split("\n", 1)[1]
        try:
            cfg = tomllib.loads(toml_text)
            record(
                "launch codex dry-run is valid TOML with a responses provider",
                cfg["model_providers"]["yunshu"]["wire_api"] == "responses"
                and cfg["model_providers"]["yunshu"]["base_url"] == URL + "/v1",
            )
        except Exception as exc:
            record("launch codex dry-run is valid TOML", False, str(exc))
        try:
            cfg = json.loads(dry["opencode"].split("\n", 1)[1])
            record(
                "launch opencode dry-run is valid JSON",
                cfg["provider"]["yunshu"]["options"]["baseURL"] == URL + "/v1",
            )
        except Exception as exc:
            record("launch opencode dry-run is valid JSON", False, str(exc))

        # The by-hand configs of CLIENTS.md parse.
        by_hand_toml = blocks("frontend/docs/guides/clients.mdx", "toml")
        by_hand_json = blocks("frontend/docs/guides/clients.mdx", "json")
        try:
            tomllib.loads(by_hand_toml[0])
            json.loads(by_hand_json[0])
            record("CLIENTS by-hand Codex TOML and opencode JSON parse", True)
        except Exception as exc:
            record(
                "CLIENTS by-hand Codex TOML and opencode JSON parse", False, str(exc)
            )
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(
        f"doc_live_check: {len(RESULTS) - len(failed)}/{len(RESULTS)} passed"
        + (f"; FAILED: {failed}" if failed else "")
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
