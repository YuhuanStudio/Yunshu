"""``python -m yunshu_verify.store backfill [--root DIR]``: fill the normalized run tables from the verdict files on disk (idempotent)."""

from __future__ import annotations

import argparse
import json
import sys

from .. import REPO_ROOT
from . import ResultStore


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("backfill",))
    ap.add_argument("--root", default=None)
    a = ap.parse_args(argv)
    st = ResultStore(a.root)
    print(json.dumps(st.backfill(REPO_ROOT)))
    st.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
