"""The report of scripts/research/load_stage_sample.py."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[2] / "scripts/research/load_stage_sample.py"
spec = importlib.util.spec_from_file_location("load_stage_sample", PATH)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_stages_gaps_and_imports():
    lines = [
        (11.0, "INFO: Waiting for application startup."),
        (13.0, "Engine loaded: /m"),
        (14.0, "Engine loaded: /m again"),
    ]
    times = script.stage_times(lines, 10.0)
    assert times == {"server_process": 1.0, "engine_loaded": 3.0}
    samples = [(10.5, [["a.py:f"]]), (12.0, [["b.py:g", "b.py:h"]]), (12.5, [])]
    got = script.gap_functions(samples, 10.0, times)
    assert [g["until"] for g in got] == ["server_process", "engine_loaded"]
    assert got[0]["seconds"] == 1.0 and got[0]["stacks"] == [("a.py:f", 1)]
    assert got[1]["stacks"] == [("b.py:g < b.py:h", 1)]
    log = "import time:       10 |    2000000 | mlx_vlm\nimport time:       10 |         5 |   inner\n"
    assert script.slow_imports(log) == [("mlx_vlm", 2.0)]
