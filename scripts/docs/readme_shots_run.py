"""One gpuq job: the pictures of the README, every feature at work, in three languages, light and dark.

    scripts/dev/gpuq submit --mem-gb 90 -- python scripts/docs/readme_shots_run.py MODEL_DIR... [--only chat,live] [--lang en]

A clean server of its own over the named models, a scratch project with a real agent session that waits for permission, and
made-up words. The built console of this tree is what is photographed. Ports 18990 (engine) and 18991 (console).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_shots  # noqa: E402
import console_shots_content as content  # noqa: E402

base = content.base
ROOT = base.ROOT
SHOTS = "chat,notes,groups,studio,agent,live,phone,engine"
# what the person says in the live talk: spoken by macOS, heard by the page as its microphone
SAID = {
    "zh-TW": ("Meijia", "你好，跟我說說台南有什麼好吃的。"),
    "zh-CN": ("Tingting", "你好，跟我说说台南有什么好吃的。"),
    "en": ("Samantha", "Hello! Tell me what is good to eat in Tainan."),
}


def spoken(lang: str, folder: Path) -> Path:
    voice, words = SAID[lang]
    out = folder / f"{lang}.wav"
    subprocess.run(
        ["/usr/bin/say", "-v", voice, "-o", str(out), "--data-format=LEI16@48000"]
        + [f"[[slnc 3000]] {words} [[slnc 60000]]"],
        check=True,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--only", default=SHOTS)
    ap.add_argument("--lang", default=",".join(console_shots.LANGS))
    ap.add_argument("--out", default=str(ROOT / "docs/images/readme"))
    args = ap.parse_args()
    home = content.SCRATCH / "readme-shots-home"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix="readme-shots-", dir=content.SCRATCH))
    (work / "models").mkdir()
    for src in args.models:
        (work / "models" / Path(src).name).symlink_to(src)
    chat_id = Path(args.models[0]).name
    content.make_project()
    env = {
        **content._hermetic.scrub()[0],
        "PLAYWRIGHT_BROWSERS_PATH": str(Path.home() / "Library/Caches/ms-playwright"),
        "HOME": str(home),
        "YUNSHU_AUTH_DISABLED": "1",
        "YUNSHU_AGENT_ROOTS": str(content.DEMO_ROOT),
        "PYTHONPATH": str(ROOT / "python"),
        "CHAT_MODEL": chat_id,
    }
    procs: list[subprocess.Popen] = []

    def start(*command: str, env: dict) -> subprocess.Popen:
        p = subprocess.Popen(
            [sys.executable, "-m", *command],
            env=env,
            cwd=ROOT,
            start_new_session=True,
        )
        procs.append(p)
        return p

    rc = 0
    try:
        engine = start(
            *("yunshu_cli", "serve", "--models-dir", str(work / "models")),
            *("--port", str(base.ENGINE), "--no-console"),
            env=content._hermetic.server_env(declared=env),
        )
        base.wait_ready(engine)
        base.chat("", chat_id, base.PROMPTS[0], 40)
        start(
            *("yunshu_console", "--engine", f"http://127.0.0.1:{base.ENGINE}"),
            *("--port", str(base.CONSOLE), "--log-level", "warning"),
            *(
                "--static-dir",
                str(ROOT / "python/yunshu_gateway/console_static"),
            ),
            env=env,
        )
        time.sleep(6)
        for lang in args.lang.split(","):
            shots = work / lang
            for name in args.only.split(","):
                if name == "agent":
                    content.make_project()  # as it was before the last language's session
                r = subprocess.run(
                    ["node", "scripts/docs/readme_shots.mjs"]
                    + [f"http://127.0.0.1:{base.CONSOLE}", str(shots), name],
                    cwd=ROOT,
                    env={
                        **env,
                        "PATH": os.environ["PATH"],
                        "FRONTEND": os.environ.get("FRONTEND", str(ROOT / "frontend")),
                        "LOCALE": lang,
                        "SPOKEN": str(spoken(lang, work)) if name == "live" else "",
                    },
                    timeout=900,
                )
                if r.returncode:
                    print(f"FAIL {lang}/{name}: rc={r.returncode}", flush=True)
                    rc = 1
            dest = Path(args.out) / lang
            dest.mkdir(parents=True, exist_ok=True)
            for png in sorted(shots.glob("*.png")):
                q = console_shots.to_webp(png, dest / f"{png.stem}.webp")
                print(f"{lang}/{png.stem}.webp q={q}", flush=True)
        return rc
    finally:
        for p in procs:
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
