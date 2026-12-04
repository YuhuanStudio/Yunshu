"""gpuq_remote treats a checkpoint path it cannot read as absent (CPU only, no GPU, no mlx).

A volume mounted but refusing the read (EINVAL on the M3 helper, 2026-11-20) makes Path.is_file()
raise OSError; model_sources must not crash gpuq's remote routing over it.
"""

import errno
import importlib
import sys
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"
sys.path.insert(0, str(DEV))


def _einval(self, *args, **kwargs):
    raise OSError(errno.EINVAL, "Invalid argument", str(self))


def test_model_sources_treats_unreadable_checkpoint_as_absent(monkeypatch, capsys):
    gpuq_remote = importlib.import_module("gpuq_remote")
    model = f"{_vpaths.MODELS_PRIMARY}/Unreadable-Model-bf16"
    monkeypatch.setattr(Path, "is_file", _einval)

    sources, synced = gpuq_remote.model_sources(
        ["python", "run.py", "--model", model], {}
    )

    assert sources == [model]
    assert synced == {model}
    err = capsys.readouterr().err
    assert model in err and "unreadable" in err and "Invalid argument" in err


def test_dir_bytes_fails_closed_on_an_unreadable_entry(monkeypatch, tmp_path):
    """Skipping an unreadable file would under-count the copy and could fill the laptop's disk: it must raise."""
    gpuq_remote = importlib.import_module("gpuq_remote")
    (tmp_path / "a.bin").write_bytes(b"x" * 10)
    real_is_file = Path.is_file

    def flaky(self, *args, **kwargs):
        if self.name == "bad.bin":
            return _einval(self)
        return real_is_file(self)

    (tmp_path / "bad.bin").write_bytes(b"y" * 99)
    monkeypatch.setattr(Path, "is_file", flaky)

    with pytest.raises(OSError):
        gpuq_remote.dir_bytes(tmp_path)
