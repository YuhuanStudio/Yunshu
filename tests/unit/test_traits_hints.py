"""Prefill-step / draft-count hints are Traits data (not LoadHooks methods) and the engine helpers read them."""

from __future__ import annotations

from yunshu_engine import settings
from yunshu_engine.arch import registry
from yunshu_engine.arch.manifest import LoadHooks, Traits
from yunshu_engine.runner_build import _max_draft, _prefill_step


def test_flash_next_declares_hints():
    t = registry.traits("qwen4_exp")
    assert t.prefill_step_setting == "YUNSHU_QWEN4_PREFILL_STEP"
    assert t.draft_block_offset == 1


def test_other_family_declares_none():
    t = registry.traits("qwen3_5")
    assert t.prefill_step_setting == ""
    assert t.draft_block_offset is None


def test_hooks_have_no_hint_methods():
    assert not hasattr(LoadHooks, "prefill_step")
    assert not hasattr(LoadHooks, "max_draft")
    assert not hasattr(registry.load_hooks({"model_type": "qwen4_exp"}), "max_draft")


def test_prefill_step_helper():
    flash = registry.traits("qwen4_exp")
    assert _prefill_step(flash, 7) == int(settings.get("YUNSHU_QWEN4_PREFILL_STEP"))
    assert _prefill_step(Traits(), 7) == 7


def test_max_draft_helper():
    flash = registry.traits("qwen4_exp")
    assert _max_draft(flash, None) == 1  # default block 2
    assert _max_draft(flash, 4) == 3
    assert _max_draft(flash, 1) == 0
    assert _max_draft(Traits(), 4) is None
