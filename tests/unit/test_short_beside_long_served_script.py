"""The verdict of scripts/research/short_beside_long_served.py."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/short_beside_long_served.py"
spec = importlib.util.spec_from_file_location("short_beside_long_served", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def _r(sent, first):
    return {"sent": sent, "first": first}


def test_only_questions_sent_before_the_long_reply_started_count():
    got = script.verdict([_r(1.0, 2.5), _r(3.0, 5.0), _r(20.0, 29.0)], long_first=10.0)
    assert got == {"beside": 2, "ttft_s": [1.5, 2.0], "worst_s": 2.0, "verdict": "PASS"}
    assert script.verdict([_r(1.0, 4.5)], long_first=10.0)["verdict"] == "FAIL"


def test_no_question_beside_the_long_prompt_is_no_pass():
    assert script.verdict([], long_first=1.0)["verdict"] == "FAIL"
