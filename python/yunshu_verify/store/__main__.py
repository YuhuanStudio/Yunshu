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
    ap.add_argument(
        "--retro",
        default=None,
        help="results.jsonl of an archived comparison to ingest as retro_records",
    )
    a = ap.parse_args(argv)
    st = ResultStore(a.root)
    counts = st.backfill(REPO_ROOT)
    if a.retro:
        from pathlib import Path

        from .runs import ingest_retro

        counts["retro_records"] = ingest_retro(st.db, Path(a.retro))
    print(json.dumps(counts))
    st.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
