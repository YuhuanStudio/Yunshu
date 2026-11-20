from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import optmatrix  # noqa: E402


def test_each_row_is_classified_by_what_proves_it(tmp_path):
    m = tmp_path / "pm.json"
    m.write_text(
        json.dumps(
            {
                "features": {
                    "a": {
                        "what": "x",
                        "cells": {"batch": {"s": "engaged"}, "generic": {"s": "na"}},
                    },
                    "b": {
                        "what": "y",
                        "cells": {
                            "batch": {"s": "engaged"},
                            "generic": {"s": "partial"},
                        },
                    },
                    "c": {"what": "z", "cells": {"batch": {"s": "engaged"}}},
                }
            }
        )
    )
    rep = SimpleNamespace(
        status={
            "feature:a@batch": "mapped",
            "feature:b@batch": "excluded",
            "feature:b@generic": "excluded",
            "feature:c@batch": "excluded",
        },
        via={
            "feature:b@batch": "unit-tested",
            "feature:b@generic": "unimplemented-gap",
            "feature:c@batch": "na-by-design",
        },
        cells={"feature:a@batch": ["cell_a"]},
    )
    table = optmatrix.rows(None, rep, m)
    got = {(r["feature"], r["path"]): r["proof"] for r in table}
    assert got == {
        ("a", "batch"): "served",
        ("a", "generic"): "na",
        ("b", "batch"): "unit",
        ("b", "generic"): "gap",
        ("c", "batch"): "gap",
    }
    assert [(r["feature"], r["path"]) for r in optmatrix.gaps(table)] == [
        ("b", "generic"),
        ("c", "batch"),
    ]
    assert "gap 2" in optmatrix.render(table)[-1]


def test_the_real_matrix_has_no_unclassified_row():
    pm = json.loads(optmatrix.MATRIX.read_text())
    rep = SimpleNamespace(status={}, via={}, cells={})
    table = optmatrix.rows(None, rep)
    assert len(table) == sum(len(f["cells"]) for f in pm["features"].values())
    assert {r["proof"] for r in table} <= {"served", "unit", "gap", "na"}
