"""Picture model adapters: where the files are, and a LoRA / LoKr file applies whole or not at all."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from yunshu_engine import diffusion_adapters as da
from yunshu_engine import settings


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(6, 4, bias=False)


def _apply(tmp_path, tensors, model, strength=1.0):
    path = tmp_path / "a.safetensors"
    mx.save_safetensors(str(path), tensors)

    def resolve(name):
        return getattr(model, name, None), model, name

    return da.load_diffusion_lora(path, resolve_module=resolve, strength=strength)


def _close(a, b):
    return np.allclose(np.array(a), np.array(b), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("down", "up"),
    [
        ("to_q.lora_down.weight", "to_q.lora_up.weight"),
        ("to_q.lora_A.weight", "to_q.lora_B.weight"),
        ("to_q.lora_A.default.weight", "to_q.lora_B.default.weight"),
        ("to_q.lora.down.weight", "to_q.lora.up.weight"),
    ],
)
def test_every_spelling_of_a_lora_adds_its_delta(tmp_path, down, up):
    model = _Model()
    x = mx.random.normal((3, 6))
    d, u = mx.random.normal((2, 6)), mx.random.normal((4, 2))
    want = model.to_q(x) + 0.5 * (x @ d.T) @ u.T
    restore, applied = _apply(tmp_path, {down: d, up: u}, model, strength=0.5)
    assert applied == 1
    assert _close(model.to_q(x), want)
    parent, attr, original = restore[0]
    setattr(parent, attr, original)
    assert isinstance(model.to_q, nn.Linear)


@pytest.mark.parametrize("decomposed", [False, True])
def test_a_lokr_is_the_kronecker_product(tmp_path, decomposed):
    model = _Model()
    x = mx.random.normal((2, 5, 6))
    w1 = mx.random.normal((2, 3))
    a, b = mx.random.normal((2, 1)), mx.random.normal((1, 2))
    w2 = a @ b
    tensors = {"to_q.lokr_w1": w1, "to_q.alpha": mx.array(0.5)}
    tensors |= (
        {"to_q.lokr_w2_a": a, "to_q.lokr_w2_b": b}
        if decomposed
        else {"to_q.lokr_w2": w2}
    )
    scale = 0.5 if decomposed else 1.0  # alpha / rank only when a factor is decomposed
    delta = mx.array(np.kron(np.array(w1), np.array(w2)))
    want = model.to_q(x) + scale * (x @ delta.T)
    _apply(tmp_path, tensors, model)
    assert _close(model.to_q(x), want)


def test_a_module_the_model_lacks_is_an_error_and_nothing_is_wrapped(tmp_path):
    model = _Model()
    d, u = mx.ones((1, 6)), mx.ones((4, 1))
    tensors = {
        "to_q.lora_down.weight": d,
        "to_q.lora_up.weight": u,
        "other.lora_down.weight": d,
        "other.lora_up.weight": u,
    }
    with pytest.raises(ValueError, match="does not fit"):
        _apply(tmp_path, tensors, model)
    assert isinstance(model.to_q, nn.Linear)


@pytest.mark.parametrize(
    ("key", "why"),
    [
        ("to_q.hada_w1_a", "LoHa"),
        ("to_q.dora_scale", "DoRA"),
        ("to_q.something", "not a LoRA"),
    ],
)
def test_a_format_that_is_not_served_says_so(tmp_path, key, why):
    with pytest.raises(ValueError, match=why):
        _apply(tmp_path, {key: mx.ones((1, 1))}, _Model())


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
