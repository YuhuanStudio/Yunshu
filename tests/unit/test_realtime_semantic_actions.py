"""Scripted turn events exercise draft, resume, backchannel and barge-in actions."""

from yunshu_engine.turn_detect.decode_chain import (
    BG_SPEAK,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
)
from yunshu_gateway.realtime.semantic_actions import SemanticActions


def test_draft_resume_and_confirmed_turn():
    state = SemanticActions()
    assert state.step(EV_TAKEN, None, playing=True) == ("speech_started", "interrupt")
    assert state.step(EV_EAGER, None, playing=False) == ("start_draft",)
    assert state.step(EV_RESUMED, None, playing=False) == ("drop_draft",)
    assert state.step(EV_EAGER, None, playing=False) == ("start_draft",)
    assert state.step(EV_TURN_END, "eager_confirm_turn_end", playing=False) == (
        "speech_stopped",
        "commit",
        "release_draft",
    )
    assert not state.speaking and not state.draft


def test_backchannel_does_not_interrupt_playback_and_recovery_starts_turn():
    state = SemanticActions()
    assert state.step(EV_BACKCHANNEL, None, playing=True) == ()
    assert state.step(BG_SPEAK, "resumed_on_no_turn_as_speak", playing=True) == (
        "speech_started",
        "interrupt",
    )
    assert state.step(EV_TURN_END, None, playing=False, create_response=False) == (
        "speech_stopped",
        "commit",
    )
