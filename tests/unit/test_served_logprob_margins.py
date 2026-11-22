import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import served_logprob_margins as s  # noqa: E402


def test_margin_is_the_lead_over_the_best_other_candidate():
    c = [
        {
            "token": "a",
            "logprob": -0.1,
            "top_logprobs": [
                {"token": "a", "logprob": -0.1},
                {"token": "b", "logprob": -2.1},
                {"token": "c", "logprob": -3.0},
            ],
        }
    ]
    assert s.margins_from(c) == [{"tok": "a", "margin": 2.0, "runner_up": "b"}]
