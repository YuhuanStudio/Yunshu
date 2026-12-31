"""The numbers scripts/research/fish_soak.py reports, without a server."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "research" / "fish_soak.py"
spec = importlib.util.spec_from_file_location("fish_soak", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_percentiles():
    values = [float(x) for x in range(1, 101)]
    assert run.percentile(values, 0.5) == 50 and run.percentile(values, 0.95) == 95
    assert run.percentile([7.0], 0.95) == 7 and run.percentile([], 0.5) is None


def test_growth_is_measured_after_warm_up():
    samples = [(t, 10.0 if t < 60 else 40.0 + t / 600) for t in range(0, 601, 5)]
    got = run.memory_summary(samples, warmup_s=60)
    assert got["peak_gib"] == 41.0 and 0.7 < got["growth_gib"] < 0.9
    assert "growth_gib" not in run.memory_summary(samples[:20], warmup_s=60)


def _result(**over):
    summary = {
        "turns": 40,
        "dropped_sessions": 0,
        "beside_errors": 0,
        "memory": {"growth_gib": 0.1},
        "first_audio_ms": {"semantic_vad": {"p95": 3000}, "server_vad": {"p95": 2000}},
    }
    summary.update(over)
    return {"finished": True, "summary": summary}


def _limits():
    import argparse

    parser = argparse.ArgumentParser()
    run.add_limits(parser)
    return parser.parse_args([])


def test_a_clean_run_passes():
    assert run.judge(_result(), _limits()) == []


@pytest.mark.parametrize(
    ("over", "line"),
    [
        ({"dropped_sessions": 1}, "session(s) lost"),
        ({"beside_errors": 2}, "failed request(s) beside"),
        ({"memory": {"growth_gib": 3.0}}, "memory grew"),
        ({"memory": {}}, "not measured"),
        (
            {"first_audio_ms": {"semantic_vad": {"p95": 65218}}},
            "semantic_vad: first audio p95",
        ),
        ({"turns": 0}, "no turn completed"),
    ],
)
def test_each_broken_limit_has_its_own_line(over, line):
    got = run.judge(_result(**over), _limits())
    assert len(got) == 1 and line in got[0], got


def test_an_unfinished_run_is_not_a_success():
    result = _result()
    del result["finished"]
    assert run.judge(result, _limits()) == ["the run did not reach its end"]
