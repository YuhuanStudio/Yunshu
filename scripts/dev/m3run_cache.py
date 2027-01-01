#!/usr/bin/env python3
"""Result cache for scripts/dev/m3run (stdlib only): a pytest run whose inputs all equal an already passed run's returns
that result instead of queueing on the helper.

m3run_cache.py get INPUTS -- CMD...     replay the cached tail and exit 0 on a hit, exit 1 on a miss
m3run_cache.py put INPUTS --rc N --tail-file F --job J --seconds S -- CMD...
                                        store a PASS (never a failure, never "nothing ran")
INPUTS: --tree T [--also NAME=COMMIT]... [--model REL=PATH]... --helper FINGERPRINT

Only pytest commands are cached, only when the output shows a pytest summary with passed tests and no failed, error
or skip-budget line. The key is the git tree hash (content, not commit: a squash-merge of an already passed branch
tree hits), every --also-tree's name and commit, every synced model's files (size, times, inode: any rewrite changes them),
the fingerprint of the models already on the helper (unit tests read $M3_MODELS without --model) and the exact argv. An
input that cannot be identified means no cache: neither a replay nor a store. Store: M3RUN_CACHE_DIR, default <build root>/m3run-cache.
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
BAD = re.compile(
    r"\b[1-9]\d* (?:failed|errors?)\b|SKIP BUDGET EXCEEDED|NOTHING RAN|interrupted",
    re.I,
)


def cache_dir() -> Path:
    env = os.environ.get("M3RUN_CACHE_DIR")
    if env:
        return Path(env)
    return Path(os.environ.get("YVP_BUILD_ROOT", "/tmp")) / "m3run-cache"


class UnknownInputError(Exception):
    """An input of the run has no identity: its result may not be cached."""


def model_identity(spec: str) -> str:
    """``REL=PATH`` -> the name and every file under PATH with size, both times and inode. The change time moves on every rewrite, also one that
    keeps the size and the modification time (``rsync -a``)."""
    rel, sep, path = spec.partition("=")
    root = Path(path)
    if not sep or not rel or not root.is_dir():
        raise UnknownInputError(f"model {spec!r}")
    files = []
    try:
        for f in sorted(root.rglob("*")):
            if not f.is_dir():
                st = f.stat()
                files.append(
                    f"{f.relative_to(root)}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_ino}"
                )
    except OSError as exc:
        raise UnknownInputError(f"model {spec!r}: {exc}") from exc
    if not files:
        raise UnknownInputError(f"model {spec!r} is empty")
    return "\0".join([rel, *files])


def key(
    tree: str,
    also: Sequence[str],
    models: Sequence[str],
    helper: str,
    argv: Sequence[str],
) -> str:
    for what, value in (("tree", tree), ("helper models", helper)):
        if not value:
            raise UnknownInputError(what)
    for a in also:
        if not all(a.partition("=")):
            raise UnknownInputError(f"also-tree {a!r}")
    h = hashlib.sha256()
    parts = (
        "2",
        tree,
        "\0".join(sorted(also)),
        "\2".join(sorted(map(model_identity, models))),
        helper,
        "\0".join(argv),
    )
    for part in parts:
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
    p.add_argument("--accept-cached", action="store_true")
    p.add_argument("--tree", required=True)
    p.add_argument("--also", action="append", default=[])
    p.add_argument("--model", action="append", default=[])
    p.add_argument("--helper", default="")
    p.add_argument("--rc", type=int, default=0)
    p.add_argument("--tail-file")
    p.add_argument("--job", default="?")
    p.add_argument("--seconds", type=int, default=0)
    o = p.parse_args(own)
    try:
        path = cache_dir() / f"{key(o.tree, o.also, o.model, o.helper, argv)}.json"
    except UnknownInputError as exc:
        print(
            f"m3run: result cache off, an input cannot be identified: {exc}",
            file=sys.stderr,
        )
        return 1 if sub == "get" else 0
    if sub == "get":
        rec = get(path) if mentions_pytest(argv) else None
        if rec is None:
            return 1
        if not o.accept_cached:
            print(
                "m3run: cached evidence is not an independent run; rerunning (use --accept-cached to acknowledge reuse, --repeat N for stability)",
                file=sys.stderr,
            )
            return 1
        age = int(time.time() - rec["finished"])
        print(
            f"m3run: CACHED PASS, no helper run: tree {o.tree[:12]} passed {age // 60} min ago (job {rec['job']}, {rec['seconds']}s). Replaying its tail:",
            file=sys.stderr,
        )
        print(rec["tail"])
        return 0
    tail = Path(o.tail_file).read_text(errors="replace") if o.tail_file else ""
    if not is_pass(argv, o.rc, tail):
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "tree": o.tree,
        "job": o.job,
        "seconds": o.seconds,
        "finished": time.time(),
        "argv": argv,
        "tail": "\n".join(tail.splitlines()[-TAIL_KEEP:]),
    }
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
