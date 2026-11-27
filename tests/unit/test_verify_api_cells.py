"""Apicell coverage that does not depend on the legacy link (CPU only, no model).

The api matrix's cells (`apicell:<feature>/<route>/<mode>`) are covered by three things: the new cells of
`specs/api_cells.toml`, `unit-tested` exclusions that name a test which asserts the cell, and `unimplemented-gap`
exclusions for the matrix's own gaps. These checks prove that, with the `legacy:` links removed, every apicell is
still covered, and that the wire-probe exclusions point at probes the wire test really runs. Each check has a
known-bad input that must fail.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.wire_harness import Script, install  # noqa: E402
from yunshu_verify import coverage as cov  # noqa: E402
from yunshu_verify import manifest, runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.items import glob_to_regex  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MATRIX = json.loads((ROOT / "python/yunshu_gateway/api_matrix.json").read_text())
WIRE = "tests/unit/test_api_parity_wire.py::test_probe"
NEW_CELLS = {
    "api_request_id_background",
    "api_metadata_chat_stored",
    "api_file_input_responses",
    "api_image_stream_background",
    "api_batch_responses_completions",
}


@functools.cache
def _apicells() -> dict:
    """Built once: it was rebuilt for every exclusion (258 x a 0.25 s manifest build = 64 s, the suite's slowest test). Callers only read it."""
    return {i: it for i, it in manifest.build().items() if i.startswith("apicell:")}


def _evaluate_without_legacy(drop_wire: bool = False):
    items = manifest.build()
    for i, it in list(items.items()):
        if i.startswith("apicell:"):
            items[i] = dataclasses.replace(it, legacy_cover=())
    excl = cov.load_exclusions()
    if drop_wire:
        excl = [e for e in excl if WIRE not in e.tests]
    return cov.evaluate(
        items,
        cov.load_specs(),
        excl,
        cov.load_baseline(),
        datetime.date.today(),
        parity=cov.load_parity(),
    )


def test_every_apicell_is_covered_without_the_legacy_link():
    rep = _evaluate_without_legacy()
    stuck = {
        i: rep.status[i] for i in _apicells() if rep.status[i] in ("legacy", "unmapped")
    }
    assert not stuck, stuck


def test_the_wire_exclusions_are_what_covers_the_legacy_apicells():
    """Negative control: without the wire-test exclusions the same items are unmapped."""
    rep = _evaluate_without_legacy(drop_wire=True)
    unmapped = [i for i in _apicells() if rep.status[i] == "unmapped"]
    assert unmapped, "the wire exclusions cover nothing, or the legacy link still does"


def _wire_checks():
    from tests.support.api_parity_wire_support import registered_checks

    return registered_checks()


def _matrix_cell(item_id: str) -> tuple[str, str, dict]:
    fid, col = item_id[len("apicell:") :].split("/", 1)
    return fid, col, MATRIX["features"][fid]["cells"][col]


def test_wire_exclusions_name_probes_the_wire_test_runs():
    checks = _wire_checks()
    bad = []
    for e in cov.load_exclusions():
        if WIRE not in e.tests:
            continue
        rx = glob_to_regex(e.pattern)
        for i in (i for i in _apicells() if rx.match(i)):
            _, col, cell = _matrix_cell(i)
            probe = cell.get("probe")
            if probe not in checks or col not in checks[probe]:
                bad.append((i, probe))
    assert not bad, bad


def test_the_probe_lookup_rejects_a_probe_the_wire_test_does_not_run():
    """Negative control: a probe name the wire test does not define is not found."""
    checks = _wire_checks()
    assert "no_such_probe" not in checks
    assert "chat/nonstream" not in checks.get("no_such_probe", {})


def _served(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["Hello", " there", "!"]))
    return client


def _cell(cid: str):
    return next(c for c in load_cells() if c.id == cid)


def test_new_cell_passes_on_the_scripted_engine(monkeypatch):
    client = _served(monkeypatch)
    with client:
        out, _ = runner.run_cell(
            _cell("api_request_id_background"),
            Ctx(client=client, vars={"model": "scripted"}),
        )
    assert out.status == "PASS", out.reasons


def test_new_cell_fails_on_a_wrong_expectation(monkeypatch):
    """Negative control: the same cell with an echoed id that the engine never sent must FAIL."""
    client = _served(monkeypatch)
    cell = _cell("api_request_id_background")
    step = list(cell.params["step"])
    step[0] = {
        **step[0],
        "expect": [{"status": 200}, {"header": "x-request-id", "eq": "rid-WRONG"}],
    }
    bad = dataclasses.replace(cell, params={**cell.params, "step": step})
    with client:
        out, _ = runner.run_cell(bad, Ctx(client=client, vars={"model": "scripted"}))
    assert out.status == "FAIL", out.reasons


def test_new_cells_are_the_ones_the_matrix_needs():
    have = {c.id for c in load_cells() if c.id in NEW_CELLS}
    assert have == NEW_CELLS
