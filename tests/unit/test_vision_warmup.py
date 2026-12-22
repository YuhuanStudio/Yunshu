"""The vision tower's kernels are compiled at load time (SPEC-46 L115, upstream splash 38cb725a's
preparePipelines): ``vision_steps.warm`` runs the tower's full call sequence on a small image the
processor accepts, so the first real image pays no pipeline-creation stall. On main there is no
warm at all — the first image compiles everything on its first dispatch.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from yunshu_engine import vision_steps


class _FakeTower:
    """The GLM-OCR tower's call surface, recording every step (CPU arrays only)."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        dim = 16
        self.patch_embed = _Record(self, "patch_embed", mx.zeros((4, dim, dim)))
        self.patch_embed.proj = type("P", (), {"weight": mx.zeros((dim, 4, 2, 2))})()
        self.rot_pos_emb = _Record(self, "rot_pos_emb", (mx.zeros((1, 4, dim)), None))
        self.blocks = [_Record(self, f"block{i}", mx.zeros((4, dim))) for i in range(3)]
        self.post_layernorm = _Record(self, "post_layernorm", mx.zeros((4, dim)))
        self.downsample = _Record(self, "downsample", mx.zeros((1, dim)))
        self.merger = _Record(self, "merger", mx.zeros((1, dim)))
        self.spatial_merge_size = 2
        self.config = type("C", (), {"out_hidden_size": dim})()


class _Record:
    def __init__(self, tower: _FakeTower, name: str, out) -> None:
        self._tower = tower
        self._name = name
        self._out = out

    def __call__(self, *a, **kw):
        self._tower.calls.append(self._name)
        return self._out


class _FakeModel:
    def __init__(self, tower) -> None:
        self.vision_tower = tower
        self.config = type("C", (), {"image_token_index": 0})()


@pytest.fixture
def glm_module():
    # supported() keys on the tower's module name — give the fake the real one's suffix
    tower = _FakeTower()
    type(tower).__module__ = "mlx_vlm.models.glm_ocr.vision"
    return tower


def _fake_prepare_inputs(
    processor, *, images, prompts, image_token_index, add_special_tokens
):
    return {
        "pixel_values": mx.zeros((4, 16)),
        "image_grid_thw": mx.array([[1, 2, 2]]),
    }


def test_warm_runs_the_whole_tower_sequence_once(monkeypatch, glm_module):
    import mlx_vlm.utils

    monkeypatch.setattr(mlx_vlm.utils, "prepare_inputs", _fake_prepare_inputs)
    model = _FakeModel(glm_module)
    assert vision_steps.warm(model, processor=object()) is True
    # the full sequence: patch_embed, rot_pos_emb, every block, post_layernorm, downsample, merger
    assert glm_module.calls == [
        "patch_embed",
        "rot_pos_emb",
        "block0",
        "block1",
        "block2",
        "post_layernorm",
        "downsample",
        "merger",
    ]


def test_warm_skips_a_model_without_the_glm_tower(monkeypatch):
    import mlx_vlm.utils

    monkeypatch.setattr(mlx_vlm.utils, "prepare_inputs", _fake_prepare_inputs)
    assert vision_steps.warm(_FakeModel(None), processor=object()) is False


def test_warm_skips_when_the_processor_yields_no_pixels(monkeypatch, glm_module):
    import mlx_vlm.utils

    def _no_pixels(
        processor, *, images, prompts, image_token_index, add_special_tokens
    ):
        return {"input_ids": mx.array([[1]])}

    monkeypatch.setattr(mlx_vlm.utils, "prepare_inputs", _no_pixels)
    assert vision_steps.warm(_FakeModel(glm_module), processor=object()) is False
    assert glm_module.calls == []
