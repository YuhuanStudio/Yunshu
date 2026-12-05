"""Read side of the verify result store's coverage sets (written by ``yunshu_verify.store.coverage_sets``).

A run keeps one ``coverage`` row per item whose status differs from its default, and a link (``coverage_runs``) to the coverage set
holding every manifest item with its default status (``coverage_set_items``); an item without a row has its default."""

from __future__ import annotations


def _has_sets(db) -> bool:
    """False for an index no ResultStore has opened since coverage sets (read-only readers never migrate it)."""
    return (
        db.execute("SELECT 1 FROM sqlite_master WHERE name='coverage_runs'").fetchone()
        is not None
    )


def run_statuses(db, run_id: str) -> dict[str, str]:
    """Item -> status of a run (empty when the run has no coverage)."""
    out = {}
    if _has_sets(db):
        out = {
            r[0]: r[1]
            for r in db.execute(
                "SELECT s.item_id, s.status FROM coverage_set_items s JOIN coverage_runs r ON r.set_id = s.set_id WHERE r.run_id=?",
                (run_id,),
            )
        }
    for item, st in db.execute(
        "SELECT item_id, status FROM coverage WHERE run_id=?", (run_id,)
    ):
        out[item] = st
    return out


def run_counts(db, run_id: str) -> dict[str, int]:
    """Items by status of a run, without materialising the items."""
    counts: dict[str, int] = {}
    if not _has_sets(db):
        return {
            st: n
            for st, n in db.execute(
                "SELECT status, COUNT(*) FROM coverage WHERE run_id=? GROUP BY status",
                (run_id,),
            )
        }
    q = (
        "SELECT COALESCE(c.status, s.status) AS st, COUNT(*) FROM coverage_set_items s JOIN coverage_runs r ON r.set_id = s.set_id "
        "LEFT JOIN coverage c ON c.run_id = r.run_id AND c.item_id = s.item_id WHERE r.run_id=? GROUP BY st"
    )
    for st, n in db.execute(q, (run_id,)):
        counts[st] = counts.get(st, 0) + n
    q = (
        "SELECT status, COUNT(*) FROM coverage c WHERE run_id=? AND NOT EXISTS (SELECT 1 FROM coverage_set_items s "
        "JOIN coverage_runs r ON r.set_id = s.set_id WHERE r.run_id = c.run_id AND s.item_id = c.item_id) GROUP BY status"
    )
    for st, n in db.execute(q, (run_id,)):
        counts[st] = counts.get(st, 0) + n
    return counts
