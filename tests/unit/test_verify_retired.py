"""yv_retired.toml: every stage and suite of the deleted yv tool has a disposition, and every `ported` one names something that exists."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import PACKAGE_DIR, ab  # noqa: E402
from yunshu_verify.coverage import load_specs  # noqa: E402

ROWS = tomllib.loads((PACKAGE_DIR / "yv_retired.toml").read_text())["retired"]
KINDS = {"ported", "command", "probe", "direct", "dropped"}


def test_every_row_has_a_known_disposition_and_a_reason_where_nothing_replaces_it():
    names = [r["name"] for r in ROWS]
    assert (
        len(names) == len(set(names)) == 87
    )  # 41 stages and 46 suites of the deleted tool
    for r in ROWS:
        assert r["kind"] in KINDS and r["where"].strip(), r
        if r["kind"] in ("direct", "dropped"):
            assert r["why"].strip(), r  # dropped means a stated reason


def test_ported_rows_name_cells_stages_and_suites_that_exist():
    cells = {c.id for c in load_specs()}
    for r in ROWS:
        if r["kind"] != "ported":
            continue
        for cell in re.findall(r"\b(ab_[a-z_]+|apc_hit_equals_cold)\b", r["where"]):
            assert cell in cells, (r["name"], cell)
        m = re.search(r"--suite ([\w-]+)", r["where"])
        if m:
            assert m.group(1) in ab.SUITES, (r["name"], m.group(1))


def test_probe_rows_name_probes_that_exist():
    from yunshu_verify import probes

    for r in ROWS:
        if r["kind"] == "probe":
            assert r["where"].rsplit(" ", 1)[-1] in probes.NAMES, r
