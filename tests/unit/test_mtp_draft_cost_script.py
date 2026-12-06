import importlib.util
from pathlib import Path


def test_medians_buckets():
    p = Path(__file__).parents[2] / "scripts/research/mtp_draft_cost.py"
    spec = importlib.util.spec_from_file_location("mtp_draft_cost", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = m.medians(
        {2: {"total": [1.0, 3.0, 2.0], "readout": [0.5]}, 1: {"total": [1.0]}}
    )
    assert out[2] == {"total": 2.0, "readout": 0.5, "n": 3}
    assert out[1]["n"] == 1
