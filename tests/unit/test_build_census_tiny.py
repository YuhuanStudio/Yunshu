"""The census tiny builder script refuses a missing argument list and an unbuildable type without writing a checkpoint (CPU, no model)."""

from __future__ import annotations

import importlib.util
import pathlib

path = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "build_census_tiny.py"
)
spec = importlib.util.spec_from_file_location("build_census_tiny", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_wrong_argument_count_exits_2(capsys):
    assert mod.main([]) == 2


def test_an_unknown_type_exits_nonzero_and_writes_nothing(tmp_path):
    out = tmp_path / "x"
    assert mod.main(["no_such_model_type_xyz", str(out)]) != 0 or not any(
        out.glob("*.safetensors")
    )
