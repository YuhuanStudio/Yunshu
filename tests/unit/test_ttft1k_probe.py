import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import pytest
from ttft1k_probe import summarize_reps


def test_median_drops_warmup():
    r = [{"a": 100.0}, {"a": 1.0}, {"a": 3.0}, {"a": 2.0}]
    assert summarize_reps(r) == {"a": 2.0}


def test_empty_raises():
    with pytest.raises(ValueError):
        summarize_reps([])


def test_parse_off():
    from ttft1k_probe import parse_off

    assert parse_off("") == []
    assert parse_off("gdn,proj") == ["gdn", "proj"]
    with pytest.raises(ValueError):
        parse_off("nope")
