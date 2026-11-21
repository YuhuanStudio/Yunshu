"""One short greedy chat request against a served Qwen4 checkpoint, plus the load-gate log lines.

usage (through scripts/realmodel/serve_and_run.sh): q4r_greedy_check.py PORT [--require-verified]
Exits nonzero unless the reply has text and finish_reason, and (with --require-verified) the server log holds the
"Qwen4 PLE hash constants verified" line the PLE constant check prints."""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

MARKERS = ("Qwen4 PLE hash constants verified", "Qwen4 config:", "split_ngram_parts")


def log_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if any(m in ln for m in MARKERS)]


def check_reply(resp: dict) -> list[str]:
    """A 24-token reply of a thinking model may be all reasoning (content empty, finish_reason length): that is a reply."""
    try:
        ch = resp["choices"][0]
        msg = ch["message"]
        bad = []
        if not (
            (msg.get("content") or "").strip()
            or (msg.get("reasoning_content") or "").strip()
        ):
            bad.append("empty content and reasoning_content")
        if not ch.get("finish_reason"):
            bad.append("no finish_reason")
        return bad
    except (KeyError, IndexError, TypeError):
        return [f"malformed response: {str(resp)[:200]}"]


def served_model(port: str) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60) as r:
        return json.loads(r.read())["data"][0]["id"]


def main(argv: list[str]) -> int:
    port = argv[0]
    bad: list[str] = []
    # the load-time lines first: they are in the server log, which the queue keeps only as a 20-line tail on failure
    log = Path(os.environ.get("TMPDIR", "/tmp")) / f"serve_and_run_{port}.log"
    try:
        lines = log_lines(log.read_text())
    except OSError as e:
        lines, bad = [], [f"server log unreadable: {e}"]
    print("\n".join(lines) or "(no gate lines in the server log)", flush=True)
    if "--require-verified" in argv and not any(
        "hash constants verified" in ln for ln in lines
    ):
        bad.append("PLE constant check did not run")
    body = {
        "model": served_model(port),
        "messages": [{"role": "user", "content": "Name three primary colors."}],
        "max_tokens": 24,
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:500])
        return 1
    print("reply:", json.dumps(resp["choices"][0]["message"])[:300])
    bad += check_reply(resp)
    for b in bad:
        print("FAIL:", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
