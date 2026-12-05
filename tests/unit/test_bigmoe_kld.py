"""bigmoe_kld.py: arm environments and the fail-closed window loader (no model, no GPU)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "bigmoe_kld",
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "bigmoe_kld.py",
)
kld = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kld)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def test_arm_env():
    assert kld.arm_env("base") == ["YUNSHU_ESTREAM_RESIDENT=0.90"]
    assert kld.arm_env("p97") == [
        "YUNSHU_ESTREAM_RESIDENT=1.0",
        "YUNSHU_ESTREAM_PRUNE_COVERAGE=0.97",
    ]
    assert kld.arm_env("a9650@pd") == [
        "YUNSHU_ESTREAM_RESIDENT=1.0",
        "YUNSHU_ESTREAM_PRUNE_COVERAGE=0.9650",
        "YUNSHU_ESTREAM_PRUNE_MODE=alias",
    ]
    assert kld.arm_env("m9300")[-1] == "YUNSHU_ESTREAM_PRUNE_MODE=mask"
    assert kld.split_arm("m9650@pd") == ("m9650", "pd") and kld.split_arm("p97") == (
        "p97",
        None,
    )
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


def test_arm_env_criterion():
    assert kld.arm_env("m9139+reap@big")[-1] == "YUNSHU_ESTREAM_PRUNE_CRITERION=reap"
    assert kld.arm_env("a8460+contrib")[-2:] == [
        "YUNSHU_ESTREAM_PRUNE_MODE=alias",
        "YUNSHU_ESTREAM_PRUNE_CRITERION=contribution",
    ]
    assert not any("CRITERION" in e for e in kld.arm_env("m9139@pd"))
