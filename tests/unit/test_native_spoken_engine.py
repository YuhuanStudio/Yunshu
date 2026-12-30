"""The shared engine overlaps writing and speech, flushes the final hidden and closes under its lease."""

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.arch.minicpm_o.speaker import NativeTurn
from yunshu_engine.omni_engine import OmniEngine
from yunshu_engine.round_driver.speech_tap import CommittedSpeechTap


class Characters:
    all_special_ids = []
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)

    @property
    def detokenizer(self):
        class Detok:
            def reset(self):
                self.last_segment = ""

            def add_token(self, token):
                self.last_segment = chr(token)

            def finalize(self):
                self.last_segment = ""

        return Detok()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_early", [False, True])
async def test_one_turn_interleaves_sound_and_text_then_closes_before_its_lease(
    cancel_early,
):
    tok, closed, released, done = Characters(), [], [], []
    raw = "Twelve words can start the spoken answer, and text keeps arriving."
    ids = tok.encode(raw)
    tap = CommittedSpeechTap()
    conditions = []

    class Head:
        def reply(self):
            return object()

        def room(self, state, words):
            return True

        def condition(self, tokens, hidden, last):
            conditions.append((tokens.tolist(), hidden.tolist()))
            return tokens

        def tokens(self, condition, sampling, limit, state):
            yield from range(25)

    class Native:
        allow_draft = True

        def prepare(self, conv, with_tap=True, voice=None):
            return mx.array([[1, 2]]), [1, 2], None, tap, None

        def turn(self, prepared, voice, **kwargs):
            turn = NativeTurn(
                tok, Head(), lambda codes, final=False: np.ones(8, np.float32), 100
            )
            tap.feed = turn.feed
            turn.tap = tap
            close = turn.close

            def finish():
                close()
                closed.append(True)

            turn.close = finish
            return turn

    @contextlib.asynccontextmanager
    async def lease():
        try:
            yield
        finally:
            assert closed == [True]
            released.append(True)

    with ThreadPoolExecutor(max_workers=1) as executor:

        class Runner:
            stop_tokens = {0}
            _executor = executor

            async def aiter_tokens(self, prompt, **kwargs):
                assert kwargs["allow_draft"] and kwargs["speech_tap"] is tap
                assert kwargs["max_tokens"] == len(ids) + 1
                stats = SimpleNamespace(consumed=0, cached_tokens=1)
                kwargs["cancel_event"].run_stats = stats
                for i, token in enumerate([*ids, 99]):
                    if i:

                        def hidden(i=i):
                            tap.stage(
                                i - 1, [ids[i - 1]], mx.array([[i - 1]], mx.float32)
                            )
                            tap.accept(i)

                        await asyncio.get_running_loop().run_in_executor(
                            executor, hidden
                        )
                    yield token
                    await asyncio.sleep(0.001)
                done.append(True)

        eng = OmniEngine(
            model=SimpleNamespace(config=SimpleNamespace(im_end_token_id=0)),
            processor=SimpleNamespace(tokenizer=tok),
            runner=Runner(),
            lease=lease,
            thinker_max_new_tokens=len(ids),
        )
        eng._executor = executor
        eng._native_speaker = Native()
        eng._setup_done = True
        saw_early_sound = False
        output = []
        async with contextlib.aclosing(eng.stream("say it")) as stream:
            async for chunk in stream:
                output.append(chunk)
                if chunk.kind == "audio" and not done:
                    saw_early_sound = True
                    if cancel_early:
                        break
    assert saw_early_sound and closed == released == [True]
    if not cancel_early:
        assert "".join(x.data for x in output if x.kind == "text") == raw
        assert "".join(tok.decode(tokens) for tokens, _ in conditions) == raw
        assert output[-1].data["finish_reason"] == "length"
        assert output[-1].data["usage"]["completion_tokens"] == len(ids)
        assert output[-1].data["usage"]["prompt_tokens_details"]["cached_tokens"] == 1
        assert output[-1].data["first_audio_after_text_s"] >= 0
