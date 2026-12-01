"""Runs right after ``test_dflash_context_leak_fixture.py`` (name order): its module installed the DFlash context patch; the
conftest module fixture must have undone it before this module starts."""

from yunshu_engine.arch.qwen35 import dflash_context


def test_the_previous_module_left_no_dflash_context_patch():
    assert not dflash_context._STATE["installed"]
    assert len(dflash_context._PATCHES) == 0
