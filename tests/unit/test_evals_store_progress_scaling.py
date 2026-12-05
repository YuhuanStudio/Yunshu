"""Eval run progress costs O(1) per row (bytes written / read per save do not grow with the run)."""

import inspect

from yunshu_gateway import evals_store
from yunshu_gateway.evals_store import EvalStore

_NEW = len(inspect.signature(EvalStore.save_progress).parameters) > 2


def _run(n):
    return {
        "id": "evalrun_" + "a" * 24,
        "eval_id": "eval_" + "b" * 24,
        "object": "eval.run",
        "created_at": 1,
        "status": "in_progress",
        "result_counts": {"total": 0},
        "_rows": [{"item": {"q": "x" * 50}} for _ in range(n)],
        "_outputs": [],
    }


def _drive(tmp_path, n, monkeypatch):
    store = EvalStore(tmp_path)
    monkeypatch.setattr(store, "get_eval", lambda eid: {})
    written = [0]
    real_w, real_wj = (
        getattr(evals_store, "atomic_write", None),
        evals_store.atomic_write_json,
    )
    import json

    if real_w is not None:
        monkeypatch.setattr(
            evals_store,
            "atomic_write",
            lambda p, d, **k: (
                written.__setitem__(0, written[0] + len(d)),
                real_w(p, d, **k),
            ),
        )
    monkeypatch.setattr(
        evals_store,
        "atomic_write_json",
        lambda p, r, **k: (
            written.__setitem__(0, written[0] + len(json.dumps(r))),
            real_wj(p, r, **k),
        ),
    )
    rec = _run(n)
    store.save(rec)
    written[0] = 0
    for i in range(n):
        item = {
            "id": f"i{i}",
            "status": "pass",
            "results": [],
            "sample": {"output": "y" * 80},
        }
        rec["_outputs"].append(item)
        rec["result_counts"]["total"] += 1
        store.save_progress(rec, item) if _NEW else store.save_progress(rec)
    return store, rec, written[0]


def test_bytes_written_grow_linearly(tmp_path, monkeypatch):
    sizes = {}
    for n in (50, 200, 800):  # n / 4n / 16n
        d = tmp_path / str(n)
        d.mkdir()
        _, _, sizes[n] = _drive(d, n, monkeypatch)
    # the old per-row full rewrite wrote ~n^2/2 records (x16 per 4x); linear stays near x4
    assert sizes[200] / sizes[50] < 6 and sizes[800] / sizes[200] < 6


def test_record_reads_back_whole(tmp_path, monkeypatch):
    store, rec, _ = _drive(tmp_path, 30, monkeypatch)
    got = store.get(rec["id"])
    assert (
        got["_outputs"] == rec["_outputs"]
        and got["_rows"] == rec["_rows"]
        and got["result_counts"]["total"] == 30
    )
    store.change(rec["id"], status="completed")
    got = store.get(rec["id"])
    assert got["status"] == "completed" and len(got["_outputs"]) == 30
    store.delete(rec["id"])
    assert not list(tmp_path.iterdir())
