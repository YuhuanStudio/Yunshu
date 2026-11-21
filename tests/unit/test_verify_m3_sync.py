"""`run --device m3` of a tiny checkpoint: it syncs to its catalog subdirectory and a missing one is refused at submit (T0)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import m3  # noqa: E402

ENTRY = {"id": "tiny-x", "dir": "tiny/x", "devices": ["m3", "m5"], "traits": ["tiny"]}


def make(root, size=10):
    d = root / "tiny" / "x"
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"0" * size)
    return d


def test_session_command_syncs_to_the_catalog_subdirectory(tmp_path):
    d = make(tmp_path)
    cmd = m3.session_command(ENTRY, "r1", None, [], str(tmp_path))
    i = cmd.index("--model-at")
    assert cmd[i + 1 : i + 3] == ["tiny/x", str(d)] and cmd[1] == "--model-at"


def test_preflight_refuses_a_missing_checkpoint_with_the_build_hint(tmp_path):
    with pytest.raises(ValueError, match=r"not available to sync.*tinyckpt build x"):
        m3.preflight(ENTRY, str(tmp_path))


def test_preflight_refuses_non_m3_rows_and_oversize_tiny_checkpoints(
    tmp_path, monkeypatch
):
    make(tmp_path)
    with pytest.raises(ValueError, match="allowlist"):
        m3.preflight({**ENTRY, "devices": ["m5"]}, str(tmp_path))
    monkeypatch.setattr(m3, "MAX_SYNC_GB", 1e-9)
    with pytest.raises(ValueError, match="cap"):
        m3.preflight(ENTRY, str(tmp_path))


def test_preflight_passes_a_present_tiny_checkpoint(tmp_path):
    d = make(tmp_path)
    assert m3.preflight(ENTRY, str(tmp_path)) == d


def test_m3run_syncs_model_at_into_the_relative_path():
    s = (Path(__file__).resolve().parents[2] / "scripts/dev/m3run").read_text()
    assert "--model-at)" in s and ".m3-home/models/$rel/" in s
