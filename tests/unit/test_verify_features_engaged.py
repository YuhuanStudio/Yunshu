"""The engagement cells of python/yunshu_verify/specs/features_engaged.toml and the wave-2 feature exclusions.

Each cell is run by its real executor against a scripted gateway (no model, no network). The good answer passes, and the
negative control is the same request whose answer shows the path did not run (a prefix hit where the opt-out forbids
one, a prompt whose token count changed because a marker was not stripped). Static checks cover the exclusions the
feature items were written against: a unit-tested item names tests that exist, and a gap names a real sentence.
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.coverage import load_exclusions, unit_test_problem  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import SPEC_DIR, load_cells  # noqa: E402

CELLS = {c.id: c for c in load_cells(SPEC_DIR) if c.file == "features_engaged.toml"}
WAVE2 = [
    e
    for e in load_exclusions()
    if e.owner == "line-verify2" and e.expires == datetime.date(2027, 1, 31)
]


class Resp:
    def __init__(self, body):
        self.status_code = 200
        self._body = body
        self.text = repr(body)
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._body


class Scripted:
    """Answers each request with the next scripted usage block and records the headers and bodies it was sent."""

    def __init__(self, usages):
        self.usages = list(usages)
        self.sent = []

    def request(self, method, path, **kw):
        self.sent.append(kw)
        usage = self.usages.pop(0)
        return Resp(
            {"id": "c", "object": "chat.completion", "choices": [], "usage": usage}
        )


def usage(prompt, cached=0):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": 2,
        "total_tokens": prompt + 2,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def run(cell_id, usages):
    client = Scripted(usages)
    executors.executor("http_case")(
        CELLS[cell_id], Ctx(client=client, vars={"model": "m", "nonce": "n1"})
    )
    return client


def test_the_four_cells_exist_and_cover_their_items():
    assert set(CELLS) == {
        "apc_media_hit",
        "cache_optout_text",
        "cache_optout_media",
        "budget_strip_text",
    }
    assert CELLS["apc_media_hit"].covers == ("feature:apc_prefix_cache@image",)
    assert CELLS["cache_optout_text"].covers == ("feature:cache_store_opt_out@batch",)
    assert CELLS["cache_optout_media"].covers == ("feature:cache_store_opt_out@image",)
    assert CELLS["budget_strip_text"].covers == (
        "feature:budget_marker_strip@batch",
        "feature:budget_marker_strip@generic",
    )
    assert all(c.level == "L1" for c in CELLS.values())


def test_media_prefix_hit_passes_when_the_repeat_reports_cached_tokens():
    client = run("apc_media_hit", [usage(180), usage(180, cached=128)])
    assert len(client.sent) == 2


def test_media_prefix_hit_negative_control_a_repeat_with_no_cache_hit_fails():
    with pytest.raises(executors.Fail, match="cached_tokens"):
        run("apc_media_hit", [usage(180), usage(180, cached=0)])


@pytest.mark.parametrize("cell_id", ["cache_optout_text", "cache_optout_media"])
def test_opt_out_passes_when_the_repeat_finds_nothing_stored(cell_id):
    client = run(cell_id, [usage(160), usage(160, cached=0)])
    # the opt-out header rides on both requests, so the repeat is judged under the same policy
    assert all(kw["headers"] == {"X-Yunshu-Cache-Store": "off"} for kw in client.sent)


@pytest.mark.parametrize("cell_id", ["cache_optout_text", "cache_optout_media"])
def test_opt_out_negative_control_a_repeat_that_hits_the_cache_fails(cell_id):
    # the first request stored its prefix despite the opt-out: the repeat then reports cached tokens
    with pytest.raises(executors.Fail, match="cached_tokens"):
        run(cell_id, [usage(160), usage(160, cached=96)])


def test_budget_marker_strip_passes_when_the_marker_adds_no_prompt_tokens():
    client = run("budget_strip_text", [usage(21), usage(21)])
    first, second = (kw["json"]["messages"] for kw in client.sent)
    assert (
        first[0]["role"] == "system" and len(second) == 1
    )  # the lone marker is the only difference


def test_budget_marker_strip_negative_control_a_marker_left_in_the_prompt_fails():
    with pytest.raises(executors.Fail, match="prompt_tokens"):
        run("budget_strip_text", [usage(27), usage(21)])


def test_every_wave2_exclusion_has_a_real_reason_and_an_owner():
    assert WAVE2, "the wave-2 exclusions are missing"
    for e in WAVE2:
        assert len(e.reason.split()) >= 8, e.pattern
        assert e.owner == "line-verify2", e.pattern


def test_every_wave2_unit_tested_item_names_tests_that_exist():
    unit = [e for e in WAVE2 if e.kind == "unit-tested"]
    assert len(unit) >= 100
    for e in unit:
        assert e.tests, e.pattern
        for ref in e.tests:
            assert unit_test_problem(ref) is None, (
                f"{e.pattern}: {unit_test_problem(ref)}"
            )


def test_wave2_gaps_name_the_missing_piece_not_a_restated_status():
    gaps = [e for e in WAVE2 if e.kind == "unimplemented-gap"]
    assert gaps
    for e in gaps:
        assert not e.reason.startswith(("engaged", "partial", "missing")), e.pattern
