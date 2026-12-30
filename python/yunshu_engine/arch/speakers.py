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
        from .minicpm_o.speaker import NativeSpeaker

        return NativeSpeaker(model, processor, runner, checkpoint, prepare)
    from ..omni_talker import TalkerSpeaker

    return TalkerSpeaker(model, processor, runner, checkpoint)


def prepare_talker(processor, conversation):
    from mlx_vlm.models.qwen3_omni_moe.omni_utils import prepare_omni_inputs

    return prepare_omni_inputs(processor, conversation)
