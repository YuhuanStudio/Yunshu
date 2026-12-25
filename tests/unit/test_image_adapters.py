"""Where the files of the picture models are looked for."""

from __future__ import annotations

import pytest

from yunshu_engine import diffusion_adapters as da
from yunshu_engine import settings


def test_files_are_looked_for_in_the_models_dir_and_beside_the_model(
    tmp_path, monkeypatch
):
    models, beside = tmp_path / "models", tmp_path / "elsewhere"
    for d in (models / "loras", beside / "z-image", tmp_path / "disk"):
        d.mkdir(parents=True)
    real = tmp_path / "disk" / "linked.safetensors"
    real.write_bytes(b"")
    (models / "loras" / "linked.safetensors").symlink_to(real)
    (beside / "control-controlnet.safetensors").write_bytes(b"")
    monkeypatch.setenv("YUNSHU_MODELS_DIR", str(models))
    monkeypatch.chdir(tmp_path)  # the working directory is never searched
    settings.clear_overrides()
    dirs = da.model_file_dirs(beside / "z-image", "loras", "controlnet")
    assert dirs == [models, models / "loras", beside]
    assert da.resolve_lora_file("linked", dirs).name == "linked.safetensors"
    assert da.resolve_controlnet_file(dirs).parent == beside
    with pytest.raises(ValueError, match="ControlNet"):
        da.resolve_controlnet_file([models])
