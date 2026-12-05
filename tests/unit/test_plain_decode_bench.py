import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import plain_decode_bench as b  # noqa: E402


def test_rate_counts_intervals():
    assert b.rate(1.0, 2.0, 101) == pytest.approx(100.0)


def test_rate_fails_closed():
    with pytest.raises(RuntimeError):
        b.rate(1.0, 1.0, 50)


def test_summarize_median():
    assert b.summarize([1.0, 3.0, 2.0])["tok_s_med"] == 2.0
