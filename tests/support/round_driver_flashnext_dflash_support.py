"""Shared helpers of test_round_driver_flashnext_dflash.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")


def make_dflash(lm):
    """(drafter, restore): the DFlash2 drafter and the undo of ``qwen4_dflash.install`` on the target classes."""
    from mlx_vlm.models.qwen4_exp.language import LanguageModel, Qwen4ExpDecoderLayer
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

    saved = {
        (cls, name): cls.__dict__.get(name, None)
        for cls, name in (
            (Qwen4ExpDecoderLayer, "__call__"),
            (LanguageModel, "__call__"),
            (LanguageModel, "_yunshu_dflash_capture"),
            (LanguageModel, "speculative_verify_dflash_hidden"),
        )
    }
    qwen4_dflash.install(lm)
    mx.random.seed(11)
    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=64,
        mask_token_id=7,
        max_position_embeddings=4096,
        block_size=6,
        num_target_layers=2,
        target_layer_ids=[0, 1],
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
        layer_types=["sliding_attention"] * 2,
        sliding_window=32,
    )
    d = DFlash2DraftModel(cfg)
    mx.eval(d.parameters())

    def restore():
        for (cls, name), value in saved.items():
            if value is None:
                if name in cls.__dict__:
                    delattr(cls, name)
            else:
                setattr(cls, name, value)

    return d, restore


@pytest.fixture(scope="module")
def dflash(tiny):
    d, restore = make_dflash(tiny[0])
    yield d
    restore()


def pin_mode(monkeypatch, plain_of, width=2):
    """Pin each step's mode: ``plain_of(steps)``, ``steps`` the plain steps plus lane rounds run so far (it does not move while the driver
    settles a queued plain step, so a mode asked for stands until it has run), and the draft width of a lane round. The depth table's
    measured width (0 = the plain step) is replaced."""
    from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash
    from yunshu_engine.depth_table import DepthTable

    state = {"rounds": 0, "batch": None}
    real_step = FlashNextDFlash.step
    real_wants = FlashNextDFlash.wants_plain

    def step(self, driver):
        out = real_step(self, driver)
        state["rounds"] += 1
        return out

    def wants(self, driver):
        state["batch"] = self
        return real_wants(self, driver)

    def choose(self, cap):
        steps = state["rounds"] + state["batch"].plain_steps
        return 0 if plain_of(steps) else max(1, min(width, cap))

    monkeypatch.setattr(FlashNextDFlash, "step", step)
    monkeypatch.setattr(FlashNextDFlash, "wants_plain", wants)
    monkeypatch.setattr(DepthTable, "choose", choose)
