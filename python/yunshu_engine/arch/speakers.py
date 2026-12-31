"""Native speaker bindings; the shared turn code never selects a model family."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..omni_speaker import Speaker


def for_model(model, processor, runner, checkpoint=None, prepare=None) -> Speaker:
    from ..omni_speaker import _checkpoint_config

    config = getattr(model, "config", None)
    if getattr(config, "tts_config", None) or _checkpoint_config(checkpoint).get(
        "tts_config"
    ):
        return native_speaker(model, processor, runner, checkpoint, prepare)
    from ..omni_talker import TalkerSpeaker

    return TalkerSpeaker(model, processor, runner, checkpoint)


def native_speaker(model, processor, runner, checkpoint=None, prepare=None) -> Speaker:
    """One per loaded model, held by its runner: the spoken answers and the live talk load the voice once."""
    from .minicpm_o.speaker import NativeSpeaker

    speaker = runner.__dict__.get("native_speaker") if runner is not None else None
    if speaker is None:
        speaker = NativeSpeaker(model, processor, runner, checkpoint, prepare)
        if runner is not None:
            runner.__dict__["native_speaker"] = speaker
    elif (
        prepare is not None
    ):  # the live talk builds it without the served prompt preparation
        speaker.prepare_served = prepare
    return speaker


def prepare_talker(processor, conversation):
    from mlx_vlm.models.qwen3_omni_moe.omni_utils import prepare_omni_inputs

    return prepare_omni_inputs(processor, conversation)
