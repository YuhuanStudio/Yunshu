#!/usr/bin/env python3
"""commit-msg check: a commit that touches engine code must declare whether it is lossless.

    commit_lossless_check.py <commit-message-file>      (a commit-msg hook passes the file; staged paths come from git)

``yunshu-verify ab`` runs the refequiv gate first (and skips the speed pairs) for a candidate whose every commit declares
``Lossless: yes`` (or a ``refactor`` subject). That default only works when the declaration exists, so a commit whose staged paths
are not all non-serving (python/yunshu_verify/impact.py) needs a ``Lossless: yes`` or ``Lossless: no`` trailer line.
Exit 1 with the reason when it is missing; exit 0 otherwise (docs / tests / scripts / verify-tool commits need nothing).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import impact, refactorgate  # noqa: E402

_ANY = re.compile(r"^lossless:\s*(yes|no)\b", re.I | re.M)


def missing_declaration(message: str, names: list[str]) -> str | None:
    """None when the commit is fine, else why it is refused."""
    if message.lstrip().startswith("Merge "):  # a merge commit declares nothing
        return None
    imp = impact.classify(names)
    if not names or not (imp.everything or imp.models):
        return None
    if _ANY.search(message) or refactorgate.declares_lossless(message):
        return None
    return (
        f"this commit touches engine code ({imp.describe()}) but does not say whether it is lossless: add a trailer line "
        "'Lossless: yes' (same tokens and dispatch; yunshu-verify ab then gates it with refequiv first) or 'Lossless: no'"
    )


def main(argv: list[str]) -> int:
    message = Path(argv[1]).read_text(encoding="utf-8", errors="replace")
    names = subprocess.run(
        ["git", "diff", "--cached", "--name-only"], capture_output=True, text=True
    ).stdout.split()
    why = missing_declaration(message, names)
    if why:
        print(f"commit-msg: {why}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
