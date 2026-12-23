"""The timing wrapper of scripts/research/first_round_probe.py."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/first_round_probe.py"
spec = importlib.util.spec_from_file_location("first_round_probe", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_only_a_slow_call_prints_and_it_names_the_new_kernels():
    out: list = []
    script.NEW_KERNELS[:] = ["k1"]
    assert script.watched("eval", lambda x: x + 1, slow=10.0, out=out.append)(1) == 2
    assert out == [] and script.NEW_KERNELS == ["k1"]
    script.watched("eval", lambda: None, slow=0.0, out=out.append)()
    assert "SLOW eval" in out[0] and "k1" in out[1]
    assert script.NEW_KERNELS == []
