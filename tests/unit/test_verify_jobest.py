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


def test_a_new_cell_uses_its_declared_estimate_not_the_whole_fixed_fallback(tmp_path):
    write_events(tmp_path, 4)
    h = jobest.history(tmp_path, MODEL)
    cells = [["ab_identity", "brand_new_cell"]] * 2
    t, why = jobest.timeout_min(
        cells, h, fallback_min=60.0, declared={"brand_new_cell": 40.0}
    )
    assert t <= 10.0 and "measured" in why
    t2, _ = jobest.timeout_min(cells, h, fallback_min=60.0)
    assert t2 == 60.0  # undeclared and unmeasured: still fail to the fixed estimate


def write_job(root: Path, name: str, gpu_s: float, cells=("ab_identity",), arms=3):
    d = root / "ab" / name
    d.mkdir(parents=True, exist_ok=True)
    spec = {"model": MODEL, "arms": [{"cells": list(cells)} for _ in range(arms)]}
    (d / "a0.a1.spec.json").write_text(json.dumps(spec))
    (d / "state.json").write_text(
        json.dumps(
            {
                "jobs": {
                    "a0.a1": {
                        "final": True,
                        "complete": True,
                        "timing": False,
                        "gpu_s": gpu_s,
                    }
                }
            }
        )
    )


def test_whole_job_p95_estimate_lands_in_the_short_lane(tmp_path):
    for i, s in enumerate((230.0, 245.0, 250.0, 240.0)):
        write_job(tmp_path, f"r{i}", s)
    jobs = jobest.job_history(tmp_path, MODEL)
    t, why = jobest.whole_job_timeout_min(
        [["ab_identity"]] * 3, jobs, fallback_min=60.0
    ) or (None, "")
    assert t is not None and 3.0 <= t <= 6.0 and "whole-job" in why  # 250 s x 1.3
    # another shape (arm count) has no samples: no whole-job estimate
    assert jobest.whole_job_timeout_min([["ab_identity"]] * 2, jobs, 60.0) is None
