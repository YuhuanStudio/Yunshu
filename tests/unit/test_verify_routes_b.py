"""Negative controls for the routes-b cells (python/yunshu_verify/specs/routes_b.toml): each one seeds a defect into a
copy of a shipped cell and must FAIL, while the shipped cell passes on the scripted engine. The fake server is the one
test_verify_wire_cells.py uses (wire_harness.install), so the real routers answer."""

from __future__ import annotations

import copy
import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.wire_harness import Script, install  # noqa: E402
from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

CELLS = {c.id: c for c in load_cells()}
BATCH = CELLS["message_batches_poll_results"]
IMAGES = CELLS["image_variations_edits_refused_by_chat_models"]


def _seed(cell, edit):
    """A copy of ``cell`` whose step list ``edit(steps)`` has changed in place (the shipped cell is not touched)."""
    steps = copy.deepcopy(cell.params["step"])
    edit(steps)
    return dataclasses.replace(cell, params={**cell.params, "step": steps})


@pytest.fixture
def served(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["Hello", " there", "!"]))
    with client:
        yield client


def _run(cell, client):
    out, _ = runner.run_cell(cell, Ctx(client=client, vars={"model": "scripted"}))
    return out


def test_shipped_batch_cell_passes_on_the_scripted_engine(served):
    assert _run(BATCH, served).status == "PASS"


def test_a_poll_that_never_reaches_its_state_fails(served):
    def edit(steps):
        steps[2]["poll"] = {
            "until": ["never-reached"],
            "field": "processing_status",
            "every": 0.2,
            "within": 1,
        }

    out = _run(_seed(BATCH, edit), served)
    assert out.status == "FAIL" and any("still" in r for r in out.reasons), out.reasons


def test_a_poll_answered_with_an_error_status_fails(served):
    def edit(steps):
        steps[2]["path"] = "/v1/messages/batches/msgbatch_nope"

    out = _run(_seed(BATCH, edit), served)
    assert out.status == "FAIL" and any("answered 404" in r for r in out.reasons), (
        out.reasons
    )


def test_a_wrong_request_count_fails(served):
    def edit(steps):
        steps[2]["expect"][2]["eq"] = 3  # request_counts.succeeded is 2

    out = _run(_seed(BATCH, edit), served)
    assert out.status == "FAIL" and any(
        "request_counts.succeeded" in r for r in out.reasons
    ), out.reasons


def test_results_that_lack_a_custom_id_fail(served):
    def edit(steps):
        steps[3]["expect"][1]["contains"] = "m-9"

    out = _run(_seed(BATCH, edit), served)
    assert out.status == "FAIL" and any("m-9" in r for r in out.reasons), out.reasons


def test_a_batch_left_undeleted_fails_the_404_after_delete(served):
    def edit(steps):
        steps[9]["expect"] = [
            {"status": 200}
        ]  # the retrieve after delete must be a 404

    out = _run(_seed(BATCH, edit), served)
    assert out.status == "FAIL", out.reasons


def test_shipped_image_refusal_cell_passes_on_the_scripted_engine(served):
    assert _run(IMAGES, served).status == "PASS"


def test_an_image_refusal_with_the_wrong_message_fails(served):
    def edit(steps):
        steps[0]["expect"][1]["contains"] = "a message the router never sends"

    out = _run(_seed(IMAGES, edit), served)
    assert out.status == "FAIL", out.reasons


def test_an_image_refusal_with_the_wrong_status_fails(served):
    def edit(steps):
        steps[1]["expect"][0]["status"] = 200

    out = _run(_seed(IMAGES, edit), served)
    assert out.status == "FAIL", out.reasons
