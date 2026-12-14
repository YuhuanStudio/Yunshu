"""An H3 directory is recognised from its files (SPEC-41), and only then; the model manager classifies it as VIDEO."""

from __future__ import annotations

from yunshu_engine.h3.bundle import find_bundle, is_h3_bundle


def _make(root, skip=None):
    files = [
        "mlx-8bit/dit_fl2va_a8g32.safetensors",
        "mlx-8bit/te_qwen3vl_a8g32.safetensors",
        "bf16/vae/minimax_h3_video_vae_fp16.safetensors",
        "bf16/vae/minimax_h3_audio_vae_fp32.safetensors",
        "tokenizer/tokenizer.json",
    ]
    for f in files:
        if f == skip:
            continue
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(b"x")


def test_complete_bundle_is_found(tmp_path):
    _make(tmp_path)
    b = find_bundle(tmp_path)
    assert (
        b is not None
        and b.dit.name == "dit_fl2va_a8g32.safetensors"
        and is_h3_bundle(tmp_path)
    )


def test_every_missing_component_disqualifies(tmp_path):
    for i, missing in enumerate(
        [
            "mlx-8bit/dit_fl2va_a8g32.safetensors",
            "mlx-8bit/te_qwen3vl_a8g32.safetensors",
            "bf16/vae/minimax_h3_video_vae_fp16.safetensors",
            "bf16/vae/minimax_h3_audio_vae_fp32.safetensors",
            "tokenizer/tokenizer.json",
        ]
    ):
        d = tmp_path / str(i)
        d.mkdir()
        _make(d, skip=missing)
        assert not is_h3_bundle(d), missing


def test_manager_classifies_a_bundle_as_video(tmp_path):
    from yunshu_engine.model_manager import ModelType
    from yunshu_engine.model_manager import _detect_model_type as detect_model_type

    _make(tmp_path)
    assert detect_model_type(str(tmp_path)) == ModelType.VIDEO
