"""Checkpoint bindings for the round driver's live-row contract."""


def for_model(engine, voice, instructions, tools, temperature):
    config = engine._config
    if not config.get("duplex_slot_protocol"):
        raise ValueError("This checkpoint has no duplex slot protocol")
    from ..duplex_session import context_tokens
    from .minicpm_o.live import LiveBackend
    from .minicpm_o.speaker import NativeSpeaker

    runner = engine._batch_runner
    speaker = getattr(runner, "duplex_speaker", None)
    if speaker is None:
        speaker = NativeSpeaker(
            engine._model, engine._processor, runner, engine._model_path
        )
        runner.duplex_speaker = speaker
    return LiveBackend(
        engine._model,
        engine._processor,
        speaker,
        voice,
        instructions,
        tools,
        temperature,
        context_tokens=context_tokens(engine),
    )
