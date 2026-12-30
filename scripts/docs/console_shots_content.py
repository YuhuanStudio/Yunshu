"""One gpuq job: Studio and Agent console shots with real content, three languages, light and dark.

    scripts/dev/gpuq submit --mem-gb 35 -- python scripts/docs/console_shots_content.py CHAT_MODEL_DIR IMAGE_MODEL_DIR

Engine in multi-model mode over a scratch dir holding the chat model and the image model; the Studio shot has one
generated image; the Agent shot follows a real opencode session (a tool row and a pending approval) on a scratch
demo project. If the model never asks for an approval within the wait, the idle session is captured and the run says so.
Ports 18990 (engine) and 18991 (console).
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

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_shots  # noqa: E402
import console_shots_run as base  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

SCRATCH = host.BUILD_ROOT / "tmp"

ROOT = base.ROOT
# a neutral, symlink-free path: the page prints it, and the docs must not carry a machine path
DEMO_ROOT = Path("/Users/Shared/yunshu-demo")
PROJECT = DEMO_ROOT / "todo-cli"
AGENT_PROMPT = (
    "Read README.md and todo.py, then add a `done` command to todo.py that marks an item "
    "as finished, and update the README."
)
FILES = {
    "README.md": "# todo-cli\n\nA tiny command-line todo list.\n\n    python todo.py add 'buy milk'\n    python todo.py list\n",
    "todo.py": (
        '"""A tiny todo list kept in todo.json."""\nimport json\nimport sys\nfrom pathlib import Path\n\n'
        "DB = Path(__file__).with_name('todo.json')\n\n\n"
        "def load():\n    return json.loads(DB.read_text()) if DB.exists() else []\n\n\n"
        "def main(argv):\n    items = load()\n"
        "    if argv[:1] == ['add']:\n        items.append({'text': ' '.join(argv[1:]), 'done': False})\n"
        "        DB.write_text(json.dumps(items))\n"
        "    elif argv[:1] == ['list']:\n        for i, it in enumerate(items):\n"
        "            print(i, '[x]' if it['done'] else '[ ]', it['text'])\n\n\n"
        "if __name__ == '__main__':\n    main(sys.argv[1:])\n"
    ),
    "test_todo.py": "import todo\n\n\ndef test_load_empty(tmp_path, monkeypatch):\n    monkeypatch.setattr(todo, 'DB', tmp_path / 'x.json')\n    assert todo.load() == []\n",
}


def make_project() -> None:
    shutil.rmtree(DEMO_ROOT, ignore_errors=True)
    PROJECT.mkdir(parents=True)
    for name, body in FILES.items():
        (PROJECT / name).write_text(body)
    subprocess.run(["git", "init", "-q"], cwd=PROJECT, check=True)
    subprocess.run(["git", "add", "."], cwd=PROJECT, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=demo",
            "-c",
            "user.email=demo@example.com",
            "commit",
            "-qm",
            "todo-cli",
        ],
        cwd=PROJECT,
        check=True,
    )


def models(env_port: int) -> list[str]:
    with urllib.request.urlopen(
        f"http://127.0.0.1:{env_port}/v1/models", timeout=30
    ) as r:
        return [m["id"] for m in json.load(r)["data"]]


def api(method: str, path: str, body: dict | None = None, timeout: float = 120):
    req = urllib.request.Request(
        f"http://127.0.0.1:{base.CONSOLE}{path}",
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def await_approval(sid: str, seen: dict, wait_s: float) -> None:
    """Follow the session's SSE until a tool row and an approval exist (or the wait ends)."""
    end = time.time() + wait_s
    req = urllib.request.Request(
        f"http://127.0.0.1:{base.CONSOLE}/v1/yunshu/agent/sessions/{sid}/events"
    )
    with urllib.request.urlopen(req, timeout=wait_s + 30) as r:
        for line in r:
            if time.time() > end:
                return
            if not line.startswith(b"data:"):
                continue
            ev = json.loads(line[5:])
            seen["types"].append(ev["type"])
            if ev["type"] == "tool":
                seen["tool"] = True
            if ev["type"] == "approval":
                seen["approval"] = ev.get("title")
                return
            if ev["type"] == "error":
                seen["error"] = ev.get("message")
                return


def main(chat_model: str, image_model: str) -> int:
    home = SCRATCH / "docs-shots-content-home"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    mdir = Path(tempfile.mkdtemp(prefix="shots-models-", dir=SCRATCH))
    for src in (chat_model, image_model):
        (mdir / Path(src).name).symlink_to(src)
    make_project()
    env = {
        **_hermetic.scrub()[0],
        "PLAYWRIGHT_BROWSERS_PATH": str(Path.home() / "Library/Caches/ms-playwright"),
        "HOME": str(home),
        "YUNSHU_DEBUG_ROUTES": "1",
        "YUNSHU_AUTH_DISABLED": "1",
        "YUNSHU_AGENT_ROOTS": str(DEMO_ROOT),
        "PYTHONPATH": str(ROOT / "python"),
    }
    for k in ("YUNSHU_AUTH_TOKEN", "YUNSHU_MODEL"):
        env.pop(k, None)
    procs: list[subprocess.Popen] = []
    try:
        eng = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_cli",
                "serve",
                "--models-dir",
                str(mdir),
                "--port",
                str(base.ENGINE),
                "--no-console",
            ],
            env=_hermetic.server_env(declared=env),
            cwd=ROOT,
            start_new_session=True,
        )
        procs.append(eng)
        base.wait_ready(eng)
        ids = models(base.ENGINE)
        print("models", ids, flush=True)
        chat_id = next((i for i in ids if "Qwen3.5" in i), None)
        if chat_id is None or not any("Z-Image" in i for i in ids):
            print("FAIL: chat or image model missing from /v1/models", flush=True)
            return 2
        base.chat(
            "", chat_id, base.PROMPTS[0], 40
        )  # loads the chat model before the agent needs it
        con = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_console",
                "--engine",
                f"http://127.0.0.1:{base.ENGINE}",
                "--port",
                str(base.CONSOLE),
                "--static-dir",
                str(ROOT / "python/yunshu_gateway/console_static"),
                "--log-level",
                "warning",
            ],
            env=env,
            cwd=ROOT,
            start_new_session=True,
        )
        procs.append(con)
        time.sleep(6)
        harnesses = api("GET", "/v1/yunshu/agent/harnesses")["data"]
        print(
            "harnesses",
            [(h["harness"], h["installed"], h.get("version")) for h in harnesses],
            flush=True,
        )
        sess = api(
            "POST",
            "/v1/yunshu/agent/sessions",
            {
                "harness": "opencode",
                "project": str(PROJECT),
                "model": chat_id,
                "auto_approve_edits": False,
            },
        )
        sid = sess["id"]
        api("POST", f"/v1/yunshu/agent/sessions/{sid}/messages", {"text": AGENT_PROMPT})
        seen: dict = {"types": []}
        t = threading.Thread(target=await_approval, args=(sid, seen, 420), daemon=True)
        t.start()
        t.join(450)
        print(
            "agent: tool row =",
            seen.get("tool", False),
            "approval =",
            seen.get("approval"),
            "error =",
            seen.get("error"),
            "events",
            len(seen["types"]),
            flush=True,
        )
        if not seen.get("approval"):
            print(
                "WARN: no approval reached; the Agent shots show whatever the session has",
                flush=True,
            )
        rc = 0
        for lang, locale in console_shots.LANGS.items():
            with tempfile.TemporaryDirectory(prefix="content-shots-") as tmp:
                r = subprocess.run(
                    [
                        "node",
                        "scripts/docs/console_shots_content.mjs",
                        f"http://127.0.0.1:{base.CONSOLE}",
                        tmp,
                    ],
                    cwd=ROOT,
                    env={**env, "LOCALE": locale},
                    timeout=900,
                )
                if r.returncode:
                    print(f"FAIL {lang}: node rc={r.returncode}", flush=True)
                    rc = 1
                    continue
                dest = ROOT / "docs/images/console" / lang
                for png in sorted(Path(tmp).glob("*.png")):
                    q = console_shots.to_webp(png, dest / (png.stem + ".webp"))
                    print(f"{lang}/{png.stem}.webp q={q}", flush=True)
        return rc
    finally:
        for p in procs:
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)
        shutil.rmtree(mdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
