"""Every generic-layer drafter satisfies the shared Drafter protocol (blocks/speculative.py), with the signatures the driver calls."""

import inspect

import pytest

from yunshu_engine.arch.deepseek.dspark import DSparkDrafter
from yunshu_engine.arch.gemma.assistant import AssistantDrafter
from yunshu_engine.blocks.speculative import Drafter, HiddenDrafter
from yunshu_engine.round_driver.dflash_row import DFlashDrafter
from yunshu_engine.round_driver.draftlm import DraftLMDrafter
from yunshu_engine.round_driver.mtp_head import MtpDrafter
from yunshu_engine.round_driver.ngram import NgramDrafter

ALL = (
    NgramDrafter,
    DFlashDrafter,
    MtpDrafter,
    DSparkDrafter,
    DraftLMDrafter,
    AssistantDrafter,
)


@pytest.mark.parametrize("cls", ALL)
def test_drafter_declares_the_protocol(cls):
    assert isinstance(object.__new__(cls), Drafter), cls.__name__
    assert isinstance(cls.mode, str) and isinstance(cls.taps, tuple)


@pytest.mark.parametrize("cls", ALL)
def test_observe_step_takes_the_window_length_and_seconds(cls):
    # the driver calls row.ngram.observe_step(len(window), seconds): the protocol must say the same
    assert list(inspect.signature(cls.observe_step).parameters)[1:] == [
        "length",
        "seconds",
    ]
    assert list(inspect.signature(Drafter.observe_step).parameters)[1:] == [
        "length",
        "seconds",
    ]


def test_the_assistant_takes_the_target_hidden():
    assert isinstance(object.__new__(AssistantDrafter), HiddenDrafter)
    assert AssistantDrafter.needs_hidden and AssistantDrafter.needs_target_cache


def test_only_the_driver_accepts():
    # no drafter implements its own accept loop: the shared block is the one place a window is verified
    for cls in ALL:
        assert not hasattr(cls, "accept") and not hasattr(cls, "accepted_length"), (
            cls.__name__
        )
