"""bigmoe_kld.py: arm environments and the fail-closed window loader (no model, no GPU)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "bigmoe_kld", Path(__file__).resolve().parents[2] / "scripts" / "research" / "bigmoe_kld.py"
)
kld = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kld)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def test_arm_env():
    assert kld.arm_env("base") == ["YUNSHU_ESTREAM_RESIDENT=0.90"]
    assert kld.arm_env("p97") == ["YUNSHU_ESTREAM_RESIDENT=1.0", "YUNSHU_ESTREAM_PRUNE=0.97"]
    with pytest.raises(SystemExit):
        kld.arm_env("x1")


def _save(path, n_ids, n_tokens):
    np.savez(
        path,
        ids=np.zeros((n_ids, 4), np.int32),
        lp=np.full((n_ids, 4), -1.0, np.float32),
        next_lp=np.zeros(n_ids, np.float32),
        tokens=np.zeros(n_tokens, np.int32),
    )


def test_a_window_that_misses_positions_is_an_error(tmp_path):
    _save(tmp_path / "ok.npz", 10, 10)
    _save(tmp_path / "short.npz", 3, 10)
    assert set(kld.load_windows(tmp_path, ["ok"])) == {"ok"}
    with pytest.raises(ValueError, match="inconsistent"):
        kld.load_windows(tmp_path, ["short"])
    with pytest.raises(FileNotFoundError):
        kld.load_windows(tmp_path, ["absent"])
