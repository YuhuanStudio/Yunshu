"""Token identity of greedy decode across engine trees / draft modes, in one gpuq job.

    python scripts/research/invcost_identity.py MODEL --out OUT.json --arm main=TREE:off --arm mine=TREE:default ...

Each arm starts a server from TREE (YUNSHU_DRAFT=off for ``off``), sends the same 4 greedy prompts (256 tokens, logprob-free,
text compared), kills the server. Exit 1 when any arm's text differs from the first arm's, or any request is short.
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
import contextlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Write a long story about a lighthouse keeper and a storm.",
    "Explain how a hash map works, step by step, with code in Python.",
    "List twenty facts about the Pacific Ocean, each with a sentence of context.",
    "Describe the history of the printing press in detail.",
]


def differing(texts: dict[str, list[str]]) -> list[tuple[str, int]]:
    """(arm, prompt index) pairs whose text differs from the first arm's."""
    names = list(texts)
    base = texts[names[0]]
    return [(n, i) for n in names[1:] for i, t in enumerate(texts[n]) if t != base[i]]


def run_arm(model: str, tree: str, draft: str, port: int, log: Path) -> list[str]:
    env = dict(
        _hermetic.scrub()[0],
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_CONSOLE="0",
        PYTHONPATH=str(Path(tree) / "python"),
    )
    if draft != "default":  # "off", "mtp" or a drafter directory
        env["YUNSHU_DRAFT"] = draft
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            model,
            "--port",
            str(port),
            "--no-console",
        ],
        cwd=tree,
        env=_hermetic.server_env(declared=env),
        stdout=open(log, "w"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(900):
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited rc={proc.returncode}") from None
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        out = []
        for i, p in enumerate(PROMPTS):
            body = {
                "model": "default",
                "messages": [{"role": "user", "content": p}],
                "max_tokens": 256,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if (
                i >= 2
            ):  # a seeded sampled row with the card's presence penalty (keyed sampling + penalty windows)
                body.update(
                    temperature=0.7, top_p=0.95, seed=1234 + i, presence_penalty=1.5
                )
            req = urllib.request.Request(
                url + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            if d["usage"]["completion_tokens"] < 200:
                raise RuntimeError(f"short reply: {d['usage']}")
            out.append(d["choices"][0]["message"]["content"])
        return out
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=TREE:DRAFT")
    ap.add_argument("--port", type=int, default=18991)
    a = ap.parse_args()
    if not 18990 <= a.port <= 18998:
        return 2
    texts: dict[str, list[str]] = {}
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        tree, draft = rest.rsplit(":", 1)
        texts[name] = run_arm(
            a.model, tree, draft, a.port, Path(a.out).with_suffix(f".{name}.log")
        )
    bad = differing(texts)
    Path(a.out).write_text(
        json.dumps({"arms": a.arm, "differ": bad, "texts": texts}, indent=1)
    )
    print("IDENTICAL" if not bad else f"DIFFER {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
