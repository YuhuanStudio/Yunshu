"""``python -m yunshu_verify.store backfill [--root DIR]``: fill the normalized run tables from the verdict files on disk (idempotent)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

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
    ap.add_argument(
        "--fullcmp",
        default=None,
        help="a fullcmp raw root (<engine>/<cell>-rN.jsonl) to ingest as fullcmp_samples + job_stats",
    )
    ap.add_argument(
        "--perop",
        default=None,
        help="a refequiv.perop result json to ingest as kernel_timing (run id = the file stem)",
    )
    a = ap.parse_args(argv)
    st = ResultStore(a.root)
    counts: dict[str, Any] = st.backfill(REPO_ROOT)
    if a.retro:
        from pathlib import Path

        from .runs import ingest_retro

        counts["retro_records"] = ingest_retro(st.db, Path(a.retro))
    if a.fullcmp:
        from pathlib import Path

        from .fullcmp import ingest_root

        counts["fullcmp"] = ingest_root(st.db, Path(a.fullcmp))
    if a.perop:
        from pathlib import Path

        from .runs import ingest_perop

        p = Path(a.perop)
        counts["kernel_timing"] = ingest_perop(st.db, p.stem, json.loads(p.read_text()))
        st.db.commit()
    print(json.dumps(counts))
    st.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
