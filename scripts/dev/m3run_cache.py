#!/usr/bin/env python3
"""Result cache for scripts/dev/m3run (stdlib only): a pytest run whose tree, models and command equal an already
passed run returns that result instead of queueing on the helper.

m3run_cache.py get --tree T --models M... -- CMD...     replay the cached tail and exit 0 on a hit, exit 1 on a miss
m3run_cache.py put --tree T --models M... --rc N --tail-file F --job J --seconds S -- CMD...
                                                       store a PASS (never a failure, never "nothing ran")

Only pytest commands are cached, only when the output shows a pytest summary with passed tests and no failed, error
or skip-budget line. The key is the git tree hash (content, not commit: a squash-merge of an already passed branch
tree hits), the sorted model names and the exact argv. Store: M3RUN_CACHE_DIR, default <build root>/m3run-cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from m3run_guard import mentions_pytest

TAIL_KEEP = 40
SUMMARY = re.compile(r"^=* ?(?:\d+ \w+(?:, )?)+.* in [\d.]+s", re.M)
BAD = re.compile(r"\b[1-9]\d* (?:failed|errors?)\b|SKIP BUDGET EXCEEDED|NOTHING RAN|interrupted", re.I)


def cache_dir() -> Path:
    env = os.environ.get("M3RUN_CACHE_DIR")
    if env:
        return Path(env)
    return Path(os.environ.get("YVP_BUILD_ROOT", "/tmp")) / "m3run-cache"


def key(tree: str, models: Sequence[str], argv: Sequence[str]) -> str:
    h = hashlib.sha256()
    for part in (tree, "\0".join(sorted(models)), "\0".join(argv)):
        h.update(part.encode() + b"\1")
    return h.hexdigest()[:32]


def is_pass(argv: Sequence[str], rc: int, tail: str) -> bool:
    """A cacheable PASS: pytest command, exit 0, a summary line with passed tests, nothing failed or skipped over budget."""
    if rc != 0 or not mentions_pytest(argv):
        return False
    last = tail.splitlines()[-TAIL_KEEP * 5 :]
    text = "\n".join(last)
    return bool(SUMMARY.search(text)) and " passed" in text and not BAD.search(text)


def get(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _split(rest: list[str]) -> tuple[list[str], list[str]]:
    cut = rest.index("--")
    return rest[:cut], rest[cut + 1 :]


def main(args: list[str] | None = None) -> int:
    args = sys.argv[1:] if args is None else args
    sub, rest = args[0], args[1:]
    own, argv = _split(rest)
    p = argparse.ArgumentParser(prog=f"m3run_cache.py {sub}")
    p.add_argument("--tree", required=True)
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--rc", type=int, default=0)
    p.add_argument("--tail-file")
    p.add_argument("--job", default="?")
    p.add_argument("--seconds", type=int, default=0)
    o = p.parse_args(own)
    path = cache_dir() / f"{key(o.tree, o.models, argv)}.json"
    if sub == "get":
        rec = get(path) if mentions_pytest(argv) else None
        if rec is None:
            return 1
        age = int(time.time() - rec["finished"])
        print(f"m3run: CACHED PASS, no helper run: tree {o.tree[:12]} passed {age // 60} min ago (job {rec['job']}, {rec['seconds']}s). Replaying its tail:", file=sys.stderr)
        print(rec["tail"])
        return 0
    tail = Path(o.tail_file).read_text(errors="replace") if o.tail_file else ""
    if not is_pass(argv, o.rc, tail):
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"tree": o.tree, "job": o.job, "seconds": o.seconds, "finished": time.time(), "argv": argv,
           "tail": "\n".join(tail.splitlines()[-TAIL_KEEP:])}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
