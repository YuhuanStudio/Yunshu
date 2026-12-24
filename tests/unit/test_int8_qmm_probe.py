"""The MLX calls of scripts/research/int8_qmm_probe.py, on the CPU stream with tiny shapes."""

import importlib.util
import json
from pathlib import Path

PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "int8_qmm_probe.py"
)
spec = importlib.util.spec_from_file_location("int8_qmm_probe", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_every_shape_runs_and_is_close_to_exact(tmp_path, monkeypatch):
    import mlx.core as mx

    monkeypatch.setattr(run, "SHAPES", ((None, 8, 64, 2), (8, 8, 64, 2)))
    with mx.stream(mx.cpu):
        run.child(tmp_path / "r.json")
    rows = json.loads((tmp_path / "r.json").read_text())
    assert len(rows) == 4 and all(r["error_fp32"] < 0.01 for r in rows)
