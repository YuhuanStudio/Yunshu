"""Hunt for a non-finite recurrent state at a short Flash-Next checkpoint: many ~1.4K-token prompts of the shape
'[i] ' + prose, APC on; any 'not storing ... non-finite recurrent state' line in the server log is a hit
(it names the token count). Run under gpuq."""

import argparse
import os
import re
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apc_restart_probe as probe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    corpus = " ".join(
        (root / f).read_text(errors="replace")
        for f in (
            "CHANGELOG.md",
            "README.md",
            "frontend/docs/developers/round-driver.mdx",
        )
    )
    corpus = re.sub(r"\s+", " ", corpus)
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    log = os.path.join(a.work, "s.log")
    p = probe.serve(a.model, a.port, home, log)
    try:
        for i in range(a.n):
            start = (i * 5003) % max(1, len(corpus) - 6000)
            probe.post(a.port, f"[{i}] " + corpus[start : start + 5200], timeout=600)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    text = Path(log).read_text(errors="replace")
    hits = re.findall(
        r"not storing a (\d+)-token checkpoint with a non-finite[^\n]*", text
    )
    stored = re.findall(r"APC store: (\d+) tokens", text)
    print(
        "requests",
        a.n,
        "checkpoints stored",
        len(stored),
        "non-finite hits",
        hits,
        flush=True,
    )
    print("VERDICT", "HIT" if hits else "NONE", flush=True)


if __name__ == "__main__":
    main()
