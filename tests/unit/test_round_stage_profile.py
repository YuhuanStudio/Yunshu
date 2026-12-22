"""The round driver's synced stage timer and its YUNSHU_LAYER2 line (2026-11-09).

Before: the Phase B round driver printed no stage split at all, so every fullcmp profile rep of a
Yunshu engine reported stages.decode_round.drafter / commit as MISSING.
"""

import importlib.util
import logging
from pathlib import Path

from tests.support.harness_path import harness_path, use_harness
from yunshu_engine.round_driver.stage_profile import RoundProfile

ROOT = Path(__file__).resolve().parents[2]


def _profile_module():
    use_harness()
    spec = importlib.util.spec_from_file_location(
        "fullcmp_profile_t", harness_path("fullcmp_profile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _round(p, rid, attention):
    p.begin()
    for stage in ("copy_lookup", "drafter", "plan", "verify", "commit"):
        p.mark(stage)
    p.end([rid], attention)


def test_off_is_a_no_op():
    p = RoundProfile(on=False)
    _round(p, 1, 0.5)
    assert p.finish(1) is None


def test_a_request_logs_every_decode_stage_once(caplog):
    p = RoundProfile(on=True)
    for _ in range(3):
        _round(p, 7, 0.0)
    with caplog.at_level(logging.INFO):
        payload = p.finish(7)
    stages = payload["stages"]["decode_round"]
    assert payload["rounds"] == 3
    assert set(stages) == {
        "drafter",
        "plan",
        "copy_lookup",
        "verify_weights",
        "verify_attention",
        "commit",
    }
    assert all(v >= 0 for v in stages.values())
    assert p.finish(7) is None  # logged once
    lines = [
        r.getMessage() for r in caplog.records if "YUNSHU_LAYER2" in r.getMessage()
    ]
    assert len(lines) == 1


def test_attention_never_exceeds_the_verify_time():
    p = RoundProfile(on=True)
    _round(p, 1, 1e9)
    stages = p.finish(1)["stages"]["decode_round"]
    assert stages["verify_weights"] == 0.0


def test_a_packed_round_reports_the_verify_total_only():
    p = RoundProfile(on=True)
    _round(p, 1, None)
    stages = p.finish(1)["stages"]["decode_round"]
    assert "verify_total" in stages and "verify_attention" not in stages


def test_the_harness_reads_the_engine_line_through_the_logger_prefix():
    fp = _profile_module()
    line = (
        "2026-11-09 10:00:00,000 INFO yunshu_engine.round_driver.stage_profile: YUNSHU_LAYER2 "
        '{"rounds": 2, "stages": {"decode_round": {"drafter": 1.0, "commit": 2.0}}}'
    )
    got = fp.parse_yunshu_layer2(line)
    assert got["stages"]["decode_round"]["drafter"] == 1.0


class _FakeWindow:
    """Stands in for gpu_window with the interposer loaded: each stage_end returns the next count."""

    def __init__(self, counts):
        self.counts = list(counts)

    def stage_begin(self):
        pass

    def stage_end(self):
        return self.counts.pop(0)


def test_dispatch_census_per_stage_only_with_the_interposer():
    p = RoundProfile(on=True)
    assert p._gw is None  # no interposer in tests: no dispatch field at all
    p._gw = _FakeWindow([1, 10, 2, 100, 5] * 2)
    _round(p, 3, 0.0)
    _round(p, 3, 0.0)
    payload = p.finish(3)
    assert payload["dispatches_per_round"] == {
        "copy_lookup": 1,
        "drafter": 10,
        "plan": 2,
        "verify": 100,
        "commit": 5,
    }
    assert not any(
        k.startswith("dispatches") for k in payload["stages"]["decode_round"]
    )


def test_no_dispatch_field_without_the_interposer():
    p = RoundProfile(on=True)
    _round(p, 1, 0.0)
    assert "dispatches_per_round" not in p.finish(1)


def test_tagged_rounds_average_per_tag_and_reset():
    """SPEC-42: a round tagged with its verify width is also summed per width, so the lane's cost by width can be read."""
    p = RoundProfile(on=True)
    for tag in (1, 1, 3):
        p.begin()
        p.mark("draft")
        p.mark("verify")
        p.end([1], None, tag=tag)
    means = p.tag_means()
    assert means[1]["rounds"] == 2 and means[3]["rounds"] == 1
    assert "verify_total" in means[1]
    assert p.tag_means() == {}
