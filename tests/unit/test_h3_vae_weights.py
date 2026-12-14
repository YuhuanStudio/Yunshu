"""Pure-python checks for the MiniMax-H3 VAE loaders: header metadata parsing, no MLX.

The loaders themselves need MLX and run only under gpuq, so they are not exercised here. These tests
cover :func:`read_vae_metadata` on a synthetic safetensors file, and confirm that the module imports
without pulling MLX in.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

from yunshu_engine.h3.vae_weights import (
    AUDIO_META_KEY,
    VIDEO_META_KEY,
    read_vae_metadata,
)

_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"


def _write_safetensors(path: Path, metadata: dict[str, str] | None) -> None:
    """A minimal safetensors file: one float32 tensor and an optional ``__metadata__`` header."""
    header: dict[str, object] = {
        "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    }
    if metadata is not None:
        header["__metadata__"] = metadata
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + struct.pack("<f", 1.0))


def test_read_vae_metadata_returns_decoded_config_keys(tmp_path: Path):
    video_cfg = {
        "latents_mean": [0.5, -0.25],
        "latents_std": [1.5, 2.0],
        "vae_clip_length": 17,
        "vae_token_drop": 3,
        "source_config": {"ch": 128, "ch_mult": [1, 2]},
    }
    audio_cfg = {
        "latents_mean": [0.0],
        "latents_std": [1.0],
        "sample_rate": 32000,
        "latent_channels": 32,
        "kwargs": {"encoder_dim": 64, "sample_rate": 32000},
    }
    path = tmp_path / "vae.safetensors"
    _write_safetensors(
        path,
        {
            VIDEO_META_KEY: json.dumps(video_cfg),
            AUDIO_META_KEY: json.dumps(audio_cfg),
        },
    )

    meta = read_vae_metadata(path)

    assert set(meta) == {VIDEO_META_KEY, AUDIO_META_KEY}
    assert meta[VIDEO_META_KEY]["vae_clip_length"] == 17
    assert meta[VIDEO_META_KEY]["source_config"]["ch_mult"] == [1, 2]
    assert meta[VIDEO_META_KEY]["latents_std"] == [1.5, 2.0]
    assert meta[AUDIO_META_KEY]["kwargs"]["encoder_dim"] == 64
    assert meta[AUDIO_META_KEY]["sample_rate"] == 32000


def test_read_vae_metadata_without_metadata_returns_empty(tmp_path: Path):
    path = tmp_path / "bare.safetensors"
    _write_safetensors(path, None)

    assert read_vae_metadata(path) == {}


def test_vae_weights_module_imports_without_mlx():
    """Importing the loader module must not load MLX, so the header reader runs anywhere."""
    code = (
        "import sys\n"
        "import yunshu_engine.h3.vae_weights as vw\n"
        "assert callable(vw.read_vae_metadata)\n"
        "assert 'mlx' not in sys.modules, 'mlx was imported by vae_weights'\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_PYTHON)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
