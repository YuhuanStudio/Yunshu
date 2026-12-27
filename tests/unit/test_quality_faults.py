"""The read-only CPU fault audit perturbs valid distributions and uses the real verdict reader."""

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import metrics, qfaults  # noqa: E402


def _records():
    rng = np.random.default_rng(132)
    n, k = 1024, 8
    ref, records = {}, {}
    for domain in ("code", "math", "prose", "zh"):
        for w in range(2):
            name = f"{domain}-{w}"
            probabilities = rng.dirichlet(np.ones(k), n) * 0.98
            order = np.argsort(-probabilities, axis=1)
            lp = np.log(np.take_along_axis(probabilities, order, axis=1))
            tokens = rng.integers(0, k, n, dtype=np.int32)
            nxt = np.log(probabilities[np.arange(n - 1), tokens[1:]])
            nxt = np.concatenate([nxt, [np.nan]])
            ref[name] = metrics.Window(order, lp, nxt, tokens)
            records[name] = dict(
                pos=np.arange(n - 1),
                ids=order[:-1],
                lp=lp[:-1],
                next_lp=nxt[:-1],
                tokens=tokens[:-1],
            )
    return ref, records


def test_noise_preserves_positions_and_a_valid_normalized_distribution():
    ref, records = _records()
    untouched = copy.deepcopy(records)
    changed = qfaults.noise(ref, records, 1.0)
    assert not np.array_equal(changed["code-0"]["lp"], records["code-0"]["lp"])
    for name, rec in records.items():
        got = changed[name]
        assert all(np.array_equal(rec[k], untouched[name][k]) for k in rec)
        assert np.array_equal(rec["tokens"], got["tokens"])
        assert np.array_equal(rec["pos"], got["pos"])
        assert (np.exp(got["lp"]).sum(axis=1) <= 1).all()
        assert (np.diff(got["lp"], axis=1) <= 0).all()
        target = ref[name].tokens[got["pos"] + 1]
        ix = (got["ids"] == target[:, None]).argmax(axis=1)
        assert np.allclose(
            got["next_lp"], np.take_along_axis(got["lp"], ix[:, None], axis=1)[:, 0]
        )


def test_bad_records_never_pass_but_associated_row_order_and_improvements_do():
    ref, records = _records()
    base = qfaults.noise(ref, records, 0.05)
    rows = qfaults.audit(ref, {"prefill": base, "decode": base}, boot=60)
    assert not any(row["finding"] for row in rows)
    for row in rows:
        if row["expected"] == "reject":
            assert row["verdict"] != "PASS", row
        elif row["expected"] == "PASS":
            assert row["verdict"] == "PASS", row
