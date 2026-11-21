"""A correctness A/B job declares the seconds its cells really took, so it lands in the queue's short lane (T0, no GPU)."""

import json
from pathlib import Path

from yunshu_verify import jobest

MODEL = "m"


def write_events(
    root: Path, n: int, wall=18.0, load=16.0, cell="ab_identity", name="r"
):
    d = root / "ab" / f"{name}-x"
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for _ in range(n):
        lines.append(
            {
                "t": "session",
                "model": MODEL,
                "arm": "base",
                "status": "done",
                "load_s": load,
            }
        )
        lines.append(
            {
                "t": "cell",
                "model": MODEL,
                "cell_id": cell,
                "arm": "base",
                "status": "PASS",
                "wall_s": wall,
            }
        )
    (d / "a0.a1.events.jsonl").write_text("\n".join(json.dumps(x) for x in lines))


def test_measured_history_gives_a_short_lane_timeout(tmp_path):
    write_events(tmp_path, 4)
    h = jobest.history(tmp_path, MODEL)
    t, why = jobest.timeout_min([["ab_identity"]] * 3, h, fallback_min=31.0)
    assert (
        t <= 10.0 and "measured" in why
    )  # 3 arms x (16 s load + 18 s cell) + overhead, x 1.5: about 3 min


def test_no_history_or_a_cell_without_samples_keeps_the_fixed_estimate(tmp_path):
    assert (
        jobest.timeout_min([["ab_identity"]], jobest.history(tmp_path, MODEL), 31.0)[0]
        == 31.0
    )
    write_events(tmp_path, 2)  # below MIN_SAMPLES
    assert (
        jobest.timeout_min([["ab_identity"]], jobest.history(tmp_path, MODEL), 31.0)[0]
        == 31.0
    )
    write_events(tmp_path, 4, name="s")
    h = jobest.history(tmp_path, MODEL)
    assert (
        jobest.timeout_min([["ab_identity", "ab_kld"]], h, 31.0)[0] == 31.0
    )  # ab_kld never measured


def test_a_long_measured_job_stays_long_and_other_models_do_not_count(tmp_path):
    write_events(tmp_path, 4, wall=900.0)
    assert (
        jobest.timeout_min(
            [["ab_identity"]] * 3, jobest.history(tmp_path, MODEL), 240.0
        )[0]
        > 10.0
    )
    assert jobest.history(tmp_path, "other") == {"cells": {}, "loads": []}


def test_the_declared_timeout_never_exceeds_the_fixed_estimate(tmp_path):
    write_events(tmp_path, 4, wall=900.0)
    assert (
        jobest.timeout_min(
            [["ab_identity"]] * 3, jobest.history(tmp_path, MODEL), 20.0
        )[0]
        == 20.0
    )
