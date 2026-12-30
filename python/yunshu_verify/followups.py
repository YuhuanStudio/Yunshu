"""One ownership registry for arm fallbacks and review follow-ups.

followups.json entries have id, optional fallback kind (exact or glob), disposition
(resolved/retained/dropped), reason and owner. Only retained kinds may engage.
allow_new is the explicit identical-output exception used by the smoke comparison.
The report checks ownership independently of base/candidate equality.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

REGISTRY = Path(__file__).with_suffix(".json")


def load(path: Path = REGISTRY) -> list[dict]:
    rows: list[dict] = json.loads(path.read_text())
    ids = set()
    for r in rows:
        if (
            not r.get("id")
            or r["id"] in ids
            or not str(r.get("owner") or "").strip()
            or not str(r.get("reason") or "").strip()
            or r.get("status") not in {"resolved", "retained", "dropped"}
        ):
            raise ValueError(f"invalid follow-up ownership: {r!r}")
        ids.add(r["id"])
    return rows


def report(verdict: dict, rows: list[dict] | None = None) -> dict:
    rows = load() if rows is None else rows
    kinds = {
        k
        for stage in verdict.get("stages", [])
        for arm in (stage.get("numbers", {}).get("kernel_fallbacks") or {}).values()
        for k in arm or []
    }
    matched = {
        k: [
            r
            for r in rows
            if r.get("status") == "retained"
            and r.get("kind")
            and fnmatch.fnmatchcase(k, r["kind"])
        ]
        for k in kinds
    }
    unowned = sorted(k for k, owners in matched.items() if not owners)
    return {
        "status": "FAIL" if unowned else "PASS",
        "unowned": unowned,
        "engaged": sorted(kinds),
        "followups": rows,
    }


def cmd_followups(a) -> int:
    verdict = json.loads(Path(a.verdict).read_text()) if a.verdict else {}
    result = report(verdict)
    print(json.dumps(result, indent=2))
    return int(result["status"] != "PASS")
