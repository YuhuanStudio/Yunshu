"""Generated == delivered: every generated token's text reaches the consumer.

The 2026-10-01 soak saw chat answers 'J' for 'JADE' (2 completion tokens). The
capture showed the engine had generated only J and EOS -- nothing was dropped on the
way out -- and these tests pin that the runner event stream never loses a piece:
the joined event text equals the detokenized generated tokens for every ending
(EOS, length, stop string) and the debug capture records the same.
"""

import json
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.support.async_events import agen, drain
from yunshu_engine.batch_runner import RunStats
from yunshu_engine.engine import Engine

EOS = 2
PIECES = {1: "J", 3: "ADE", 4: " code", 5: "!", 6: "é"}


class _Detok:
    def __init__(self):
        self.text, self.last_segment = "", ""

    def reset(self):
        self.text = self.last_segment = ""

    def add_token(self, t):
        self.last_segment = PIECES[t]
        self.text += self.last_segment

    def finalize(self):
        self.last_segment = ""


class _Tok:
    detokenizer = _Detok()

    def encode(self, text, add_special_tokens=False):
        return []


def _events(generated, *, max_tokens=32, stop=None):
    eng = Engine.__new__(Engine)
    eng._tokenizer = _Tok()
    eng._get_eos_ids = lambda: [EOS]

    @agen
    def aiter_tokens(input_ids, stats, **_):
        for t in generated:
            stats.generated += 1
            yield t

    eng._batch_runner = SimpleNamespace(aiter_tokens=aiter_tokens)
    return drain(
        eng._runner_events(
            mx.array([5, 6, 7]),
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=None,
            stop=stop,
            stop_token_ids=None,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            logit_bias=None,
            json_schema=None,
            enable_thinking=False,
            thinking_budget=None,
            cancel_event=None,
            stats=RunStats(),
        )
    )


def _delivered(events):
    return "".join(e[0] for e in events)


@pytest.mark.parametrize(
    "generated, expected, finish",
    [
        ([1, 3, EOS], "JADE", "stop"),
        ([1, EOS], "J", "stop"),
        ([1, 3, 4, 5], "JADE code!", "stop"),
        ([1, 6, 3, EOS], "JéADE", "stop"),
    ],
)
def test_every_generated_piece_is_delivered(generated, expected, finish):
    ev = _events(generated)
    assert _delivered(ev) == expected
    assert ev[-1][3] == finish
    # the finish never precedes content: only the last event carries a reason
    assert all(e[3] is None for e in ev[:-1])


def test_length_finish_keeps_the_last_piece():
    ev = _events([1, 3, 4], max_tokens=2)
    assert _delivered(ev) == "JADE"
    assert ev[-1][3] == "length"


def test_stop_string_delivers_text_before_the_match_only():
    ev = _events([1, 3, 4, 5], stop=["!"])
    assert _delivered(ev) == "JADE code"
    assert ev[-1][3] == "stop"


def test_stop_string_holdback_is_flushed_when_generation_ends_first():
    # "AD" could start the stop string "ADX": held back, then released at EOS
    ev = _events([1, 3, EOS], stop=["ADEX"])
    assert _delivered(ev) == "JADE"


def test_debug_capture_matches_delivery(monkeypatch, tmp_path):
    path = tmp_path / "capture.jsonl"
    monkeypatch.setenv("YUNSHU_DEBUG_STREAM_CAPTURE", str(path))
    ev = _events([1, 3, EOS])
    row = json.loads(path.read_text().splitlines()[-1])
    assert row["token_ids"] == [1, 3, EOS]
    assert row["text"] == _delivered(ev) == "JADE"
    assert row["finish"] == "stop"
    assert row["prompt_tokens"] == 3


def test_debug_capture_is_private_to_the_user(monkeypatch, tmp_path):
    """The capture holds every generated text and prompt length: no group / world read bits."""
    import stat

    path = tmp_path / "newdir" / "capture.jsonl"
    monkeypatch.setenv("YUNSHU_DEBUG_STREAM_CAPTURE", str(path))
    _events([1, 3, EOS])
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_many_concurrent_streams_wait_on_the_event_loop_not_on_threads():
    """Chat streams consume ``BatchRunner.aiter_tokens`` on the loop: far more concurrent streams than the old 64-thread
    consumer pool all progress together, and none of them holds a thread."""
    import asyncio
    import threading

    eng = Engine.__new__(Engine)
    eng._tokenizer = _Tok()
    eng._get_eos_ids = lambda: [EOS]
    gate = asyncio.Event
    state = {"arrived": 0}
    handoffs = []  # every thread started or executor job submitted while the streams run
    real_start = threading.Thread.start
    real_run = asyncio.BaseEventLoop.run_in_executor
    threading.Thread.start = lambda self: (handoffs.append("thread"), real_start(self))[
        1
    ]
    asyncio.BaseEventLoop.run_in_executor = lambda self, *a, **k: (
        handoffs.append("executor"),
        real_run(self, *a, **k),
    )[1]

    async def aiter_tokens(input_ids, stats, **_):
        state["arrived"] += 1
        if state["arrived"] == 200:
            state["all_arrived"].set()
        await state["gate"].wait()  # every stream is parked here at once
        for t in (1, 3, EOS):
            stats.generated += 1
            yield t

    eng._batch_runner = SimpleNamespace(aiter_tokens=aiter_tokens)

    async def one():
        return [
            e
            async for e in eng._runner_events(
                mx.array([5, 6, 7]),
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                seed=None,
                stop=None,
                stop_token_ids=None,
                repetition_penalty=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                logit_bias=None,
                json_schema=None,
                enable_thinking=False,
                thinking_budget=None,
                cancel_event=None,
                stats=RunStats(),
            )
        ]

    async def main():
        state["gate"] = gate()
        state["all_arrived"] = asyncio.Event()
        tasks = [asyncio.ensure_future(one()) for _ in range(200)]
        await state["all_arrived"].wait()  # all 200 are parked on the loop at the gate
        assert not any(t.done() for t in tasks)
        state["gate"].set()
        return await asyncio.gather(*tasks)

    try:
        out = asyncio.run(main())
    finally:
        threading.Thread.start = real_start
        asyncio.BaseEventLoop.run_in_executor = real_run
    assert all(_delivered(ev) == "JADE" for ev in out)
    assert handoffs == []  # no stream parked a thread or an executor job


def test_early_stop_closes_the_runner_token_stream_before_returning():
    """A stop token / stop string ends the consumer at once: the runner's token generator is closed
    (job.abandoned set) before the consumer returns, not a loop tick later via the asyncgen finalizer."""
    import asyncio

    eng = Engine.__new__(Engine)
    eng._tokenizer = _Tok()
    eng._get_eos_ids = lambda: [EOS]
    state = {"closed": False, "rounds_after_stop": 0}

    async def aiter_tokens(input_ids, stats, **_):
        try:
            for t in (1, 3, EOS, 4, 4, 4):
                stats.generated += 1
                yield t
        finally:
            state["closed"] = True

    eng._batch_runner = SimpleNamespace(aiter_tokens=aiter_tokens)

    async def main():
        out = [
            e
            async for e in eng._runner_events(
                mx.array([5, 6, 7]),
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                seed=None,
                stop=None,
                stop_token_ids=None,
                repetition_penalty=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                logit_bias=None,
                json_schema=None,
                enable_thinking=False,
                thinking_budget=None,
                cancel_event=None,
                stats=RunStats(),
            )
        ]
        return out, state["closed"]

    out, closed_at_return = asyncio.run(main())
    assert out[-1][3] == "stop"
    assert closed_at_return  # no extra loop tick was needed


@pytest.mark.parametrize("schema", [{}, ""])
def test_falsy_json_schema_still_compiles_off_the_event_loop(schema):
    import asyncio
    import threading

    eng = Engine.__new__(Engine)
    eng._tokenizer = _Tok()
    eng._get_eos_ids = lambda: [EOS]
    seen = {}

    def build(js):
        seen["thread"] = threading.current_thread()
        return None

    eng._build_text_constraint = build

    @agen
    def aiter_tokens(input_ids, stats, **_):
        stats.generated += 1
        yield EOS

    eng._batch_runner = SimpleNamespace(aiter_tokens=aiter_tokens)

    async def main():
        loop_thread = threading.current_thread()
        async for _ in eng._runner_events(
            mx.array([5, 6, 7]),
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=None,
            stop=None,
            stop_token_ids=None,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            logit_bias=None,
            json_schema=schema,
            enable_thinking=False,
            thinking_budget=None,
            cancel_event=None,
            stats=RunStats(),
        ):
            pass
        return loop_thread

    loop_thread = asyncio.run(main())
    assert seen["thread"] is not loop_thread
