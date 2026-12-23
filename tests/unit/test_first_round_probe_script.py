"""The timing wrapper of scripts/research/first_round_probe.py."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/first_round_probe.py"
spec = importlib.util.spec_from_file_location("first_round_probe", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_only_a_slow_call_prints():
    out: list = []
    assert script.watched("eval", lambda x: x + 1, slow=10.0, out=out.append)(1) == 2
    assert out == []
    script.watched("eval", lambda: None, slow=0.0, out=out.append)()
    assert "SLOW eval" in out[0]
