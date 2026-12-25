"""Turn a run's cell results into the coverage rows stored with it and into the text summary the CLI prints."""

from __future__ import annotations

from .coverage import Report
from .runner import tally_line

WORST = ("FAIL", "INFRA", "INCONCLUSIVE", "NOT_RUN", "PASS", "N/A")


def coverage_events(
    run_id: str, rep: Report, cell_status: dict[str, list[str]]
) -> list[dict]:
    """The coverage of a run: its set (every manifest item with the status it has when no cell ran: EXCLUDED for an excluded item,
    NOT_RUN otherwise, plus its cells; the store keeps it once per manifest) and one row for each item whose status differs, i.e.
    mapped items take the worst status of their cells in this run."""
    defaults, rows = [], []
    for item, st in sorted(rep.status.items()):
        cells = rep.cells.get(item, [])
        default = "EXCLUDED" if st == "excluded" else "NOT_RUN"
        defaults.append([item, default, cells])
        if st == "mapped":
            ran = [s for c in cells for s in cell_status.get(c, [])]
            status = next((w for w in WORST if w in ran), "NOT_RUN")
            if status != default:
                rows.append(
                    {
                        "t": "coverage",
                        "run_id": run_id,
                        "item_id": item,
                        "status": status,
                        "cell_ids": cells,
                    }
                )
    return [{"t": "coverage_defaults", "run_id": run_id, "items": defaults}, *rows]


def summary(
    run_id: str, tier: str, verdict: str, cells: list[dict], wall_s: float
) -> list[str]:
    counts: dict[str, int] = {}
    for c in cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    lines = [
        f"run {run_id}  tier={tier}  verdict={verdict}  wall={wall_s:.1f}s",
        "  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())),
        "  " + tally_line([c["status"] for c in cells]),
    ]
    for c in cells:
        if c["status"] not in ("PASS", "N/A"):
            lines.append(
                f"  {c['status']:<8}{c['cell_id']}  {'; '.join(c.get('reasons') or [])[:300]}"
            )
    return lines
