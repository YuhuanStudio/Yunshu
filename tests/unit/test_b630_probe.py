import importlib.util
from pathlib import Path


def _probe():
    path = Path(__file__).parents[2] / "scripts" / "research" / "b630_yield_probe.py"
    spec = importlib.util.spec_from_file_location("b630_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summary_and_words():
    mod = _probe()
    assert mod.summary([]) == {"n": 0}
    s = mod.summary([0.1] * 39 + [1.0])
    assert s == {"n": 40, "median_ms": 100, "p90_ms": 100, "worst_ms": 1000}
    assert mod.words(5, 1) == mod.words(5, 1)
    assert len(mod.words(5, 1).split()) == 5


def test_the_deciding_rule():
    path = Path(__file__).parents[2] / "scripts" / "research" / "b630_decide.py"
    spec = importlib.util.spec_from_file_location("b630_decide", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def arm(p90, turns):
        return {"p90": p90, "turns": turns}

    base = arm(400, 100)
    assert mod.verdict(base, arm(400, 90), arm(300, 60)) == "B"
    assert mod.verdict(base, arm(400, 90), arm(310, 60)) == "A"
    assert mod.verdict(base, arm(400, 90), arm(300, 59)) == "A"
    assert mod.verdict(base, arm(500, 90), arm(400, 59)) == "neither"
    assert mod.pooled([{"ttft_ms": [3, 1, 2], "background_turns": 4}]) == {
        "n": 3, "median": 2, "p90": 3, "worst": 3, "turns": 4,
    }  # fmt: skip
