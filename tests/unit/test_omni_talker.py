"""The omni Thinker-on-driver path: Talker back end helper and OmniEngine's driver route, on CPU fakes."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine import omni_talker
from yunshu_engine.omni_engine import OmniEngine

AUDIO, IMAGE, VIDEO, IM_START, USER, ASSIST, SYSTEM = 90, 91, 92, 5, 6, 7, 8
D = 4


def _config():
    return SimpleNamespace(
        im_start_token_id=IM_START,
        im_end_token_id=151645,
        user_token_id=USER,
        assistant_token_id=ASSIST,
        system_token_id=SYSTEM,
        tts_bos_token_id=1,
        tts_eos_token_id=2,
        tts_pad_token_id=3,
        thinker_config=SimpleNamespace(
            audio_token_id=AUDIO, image_token_id=IMAGE, video_token_id=VIDEO
        ),
        talker_config=SimpleNamespace(accept_hidden_layer=24, speaker_id={"ethan": 7}),
    )


class _AppendDetok:
    """Append-only streaming detokenizer like mlx-lm's: add_token / last_segment / finalize."""

    def __init__(self, decode):
        self._decode, self.ids, self.off = decode, [], 0

    def reset(self):
        self.ids, self.off = [], 0

    def add_token(self, t):
        self.ids.append(t)

    def finalize(self):
        pass

    @property
    def last_segment(self):
        t = self._decode(self.ids)
        seg, self.off = t[self.off :], len(t)
        return seg


def _fake_proc(decode=lambda ids, **k: "".join(chr(65 + i % 26) for i in ids)):
    return SimpleNamespace(
        decode=decode,
        tokenizer=SimpleNamespace(detokenizer=_AppendDetok(decode), all_special_ids=[]),
    )


class _FakeModel:
    def __init__(self, codes=5):
        self.config = _config()
        self.calls = []
        self.codes = codes
        embed = lambda ids: mx.ones((*ids.shape, D)) * ids[..., None].astype(mx.float32)  # noqa: E731
        self.thinker = SimpleNamespace(
            language_model=SimpleNamespace(model=SimpleNamespace(embed_tokens=embed))
        )
        model = self

        class _Talker:
            text_projection = staticmethod(lambda x: x)

            @staticmethod
            def generate_stream(**kw):
                model.calls.append(("talker", kw["talker_input_ids"].shape))
                for i in range(model.codes):
                    yield mx.full((1, 2), float(i))

        class _C2W:
            @staticmethod
            def stream_decode(buf, chunk, left, decoded):
                return mx.ones((1, 3)), decoded + 1

            @staticmethod
            def flush_decode(buf, left, decoded):
                return mx.ones((1, 2)) * 2

        self.talker = _Talker()
        self.code2wav = _C2W()

    def _get_talker_user_parts(self, start, end, mm_mask, hidden, embed):
        self.calls.append(("user", start, end, mm_mask[0, start:end].tolist()))
        return mx.zeros((1, end - start, D))

    def _get_talker_assistant_parts(self, start, end, spk, embed, pad, bos, eos):
        self.calls.append(("assistant", start, end, spk))
        return (
            mx.zeros((1, 9, D)),
            mx.zeros((1, 9), dtype=mx.int32),
            mx.zeros((1, 2, D)),
        )


def test_thinker_ids_keep_the_end_token_generate_stream_reports():
    stops = {151645, 151643}
    assert omni_talker.thinker_ids([1, 2, 151643], 8, 151645, stops) == [1, 2, 151645]
    assert omni_talker.thinker_ids([1, 2], 8, 151645, stops) == [1, 2, 151645]
    assert omni_talker.thinker_ids([1, 2, 3], 3, 151645, stops) == [1, 2, 3]


def test_speech_tap_asks_the_accept_layer_at_multimodal_positions():
    tap = omni_talker.speech_tap_for(_FakeModel(), [5, 6, AUDIO, AUDIO, 9, IMAGE])
    assert tap.layer_idx == 25 and tap.positions == [2, 3, 5]


def test_scatter_hidden_places_rows_and_zeros_elsewhere():
    rows = mx.arange(8, dtype=mx.float32).reshape(2, 4) + 1
    full = omni_talker.scatter_hidden(rows, [1, 4], 6, mx.float32)
    assert full.shape == (1, 6, 4)
    assert (
        full[0, 1].tolist() == rows[0].tolist()
        and full[0, 4].tolist() == rows[1].tolist()
    )
    assert float(mx.abs(full[0, 0]).sum()) == 0.0


def test_talker_stream_builds_user_and_last_assistant_segments_only():
    m = _FakeModel(codes=5)
    prompt = mx.array(
        [[IM_START, SYSTEM, 10, IM_START, USER, AUDIO, 11, IM_START, ASSIST]]
    )
    seq = mx.concatenate([prompt, mx.array([[12, 13]])], axis=1)
    hidden = mx.zeros((1, 11, D))
    out = list(
        omni_talker.talker_audio_stream(
            m,
            prompt,
            seq,
            hidden,
            mx.ones((1, 11, D)),
            speaker="Ethan",
            talker_max_new_tokens=9,
            talker_temperature=0.0,
            chunk_size=2,
        )
    )
    kinds = [c[0] for c in m.calls]
    assert kinds == ["user", "assistant", "talker"]
    assert m.calls[0][1:3] == (3, 7) and m.calls[0][3] == [False, False, True, False]
    assert m.calls[1][1:3] == (7, 11) and m.calls[1][3] == 7
    # codes 2..5 each trigger a chunk decode (>= chunk_size), then the flush
    assert len(out) == 5 and all(o.dtype == mx.float32 for o in out)


def test_talker_stream_rejects_an_unknown_speaker():
    m = _FakeModel()
    p = mx.array([[IM_START, USER]])
    with pytest.raises(NotImplementedError):
        next(
            omni_talker.talker_audio_stream(
                m,
                p,
                p,
                mx.zeros((1, 2, D)),
                mx.zeros((1, 2, D)),
                speaker="nobody",
                talker_max_new_tokens=1,
                talker_temperature=0.0,
            )
        )


def test_engine_runs_the_thinker_on_the_runner(monkeypatch):
    model = _FakeModel(codes=3)
    seen = {}

    class _Runner:
        stop_tokens = {151645}
        _executor = None

        def busy(self):
            return False

        async def aiter_tokens(self, ids, **kw):
            seen["ids"], seen["kw"] = list(ids), kw
            for _t in [40, 41]:
                yield _t

    runner = _Runner()
    proc = _fake_proc()
    eng = OmniEngine(model=model, processor=proc, runner=runner, talker_temperature=0.0)
    eng._executor = SimpleNamespace(submit=None)
    prompt = mx.array([[IM_START, USER, AUDIO, IM_START, ASSIST]])
    tap = omni_talker.speech_tap_for(model, [IM_START, USER, AUDIO, IM_START, ASSIST])
    tap.absorb(mx.ones((1, 5, D)), 0)
    monkeypatch.setattr(
        eng,
        "_prepare_driver",
        lambda conv, **kw: (
            prompt,
            [IM_START, USER, AUDIO, IM_START, ASSIST],
            None,
            tap,
            123456,
        ),
    )

    class _Inline:
        def submit(self, fn, *a):
            from concurrent.futures import Future

            f = Future()
            f.set_result(fn(*a))
            return f

    monkeypatch.setattr(eng, "_get_executor", lambda: _Inline())

    async def run():
        out = []
        async for kind, data in eng._iter_materialized([], "Ethan", 8):
            out.append((kind, data))
        return out

    got = asyncio.new_event_loop().run_until_complete(run())
    assert seen["kw"]["speech_tap"] is tap and seen["kw"]["temperature"] == 0.0
    assert seen["kw"]["apc_semantic_hash"] == 123456
    assert got[0][0] == "text" and eng._prev_text_ids == [40, 41, 151645]
    audio = [x for x in got if x[0] == "audio"]
    assert [k for k, _ in got[: len(got) - len(audio)]] == ["text"] * (
        len(got) - len(audio)
    )
    assert audio and all(
        isinstance(d, np.ndarray) and d.dtype == np.float32 for _, d in audio
    )


def test_a_cancelled_turn_stops_after_the_thinker_and_runs_no_talker(monkeypatch):
    model = _FakeModel()
    event = threading.Event()

    class _Runner:
        stop_tokens = {151645}
        _executor = None

        def busy(self):
            return False

        async def aiter_tokens(self, ids, **kw):
            event.set()  # the client goes away while the Thinker row runs
            yield 40

    eng = OmniEngine(model=model, processor=_fake_proc(), runner=_Runner())
    prompt = mx.array([[IM_START, USER, 9, IM_START, ASSIST]])
    tap = omni_talker.speech_tap_for(model, [IM_START, USER, 9, IM_START, ASSIST])
    monkeypatch.setattr(
        eng, "_prepare_driver", lambda conv, **kw: (prompt, [1], None, tap, None)
    )

    class _Inline:
        def submit(self, fn, *a):
            from concurrent.futures import Future

            f = Future()
            f.set_result(fn(*a))
            return f

    monkeypatch.setattr(eng, "_get_executor", lambda: _Inline())

    async def run():
        return [x async for x in eng._iter_materialized([], "Ethan", 8, event)]

    assert asyncio.new_event_loop().run_until_complete(run()) == []
    assert model.calls == []


def test_the_engine_holds_no_stream_path_and_no_single_flight_lock():
    engine = OmniEngine(model=_FakeModel(), processor=None)
    for name in ("generate_stream", "_busy", "_make_gen"):
        assert not hasattr(engine, name), name


def test_a_cancel_between_talker_chunks_closes_the_generator(monkeypatch):
    model = _FakeModel(codes=6)
    event = threading.Event()
    closed = []
    real = omni_talker.talker_audio_stream

    def watched(*a, **k):
        inner = real(*a, **k)
        try:
            yield from inner
        finally:
            closed.append(True)
            inner.close()

    monkeypatch.setattr(omni_talker, "talker_audio_stream", watched)

    class _Runner:
        stop_tokens = {151645}
        _executor = None

        def busy(self):
            return False

        async def aiter_tokens(self, ids, **kw):
            yield 40

    proc = _fake_proc(lambda ids, **k: "x")
    eng = OmniEngine(
        model=model, processor=proc, runner=_Runner(), talker_temperature=0.0
    )
    ids = [IM_START, USER, 9, IM_START, ASSIST]
    prompt = mx.array([ids])
    tap = omni_talker.speech_tap_for(model, ids)
    tap.absorb(mx.ones((1, 5, D)), 0)
    monkeypatch.setattr(
        eng, "_prepare_driver", lambda conv, **kw: (prompt, ids, None, tap, None)
    )

    class _Inline:
        def submit(self, fn, *a):
            from concurrent.futures import Future

            f = Future()
            f.set_result(fn(*a))
            return f

    monkeypatch.setattr(eng, "_get_executor", lambda: _Inline())

    async def run():
        audio = 0
        async for kind, _ in eng._iter_materialized([], "Ethan", 8, event):
            if kind == "audio":
                audio += 1
                event.set()
        return audio

    assert asyncio.new_event_loop().run_until_complete(run()) == 1
    assert closed == [True]


class _Inline:
    def submit(self, fn, *a):
        from concurrent.futures import Future

        f = Future()
        f.set_result(fn(*a))
        return f


def _engine(model, runner, monkeypatch, proc=None):
    proc = proc or _fake_proc()
    eng = OmniEngine(model=model, processor=proc, runner=runner, talker_temperature=0.0)
    ids = [IM_START, USER, 9, IM_START, ASSIST]
    tap = omni_talker.speech_tap_for(model, ids)
    tap.absorb(mx.ones((1, 5, D)), 0)
    monkeypatch.setattr(
        eng,
        "_prepare_driver",
        lambda conv, **kw: (mx.array([ids]), ids, None, tap, None),
    )
    monkeypatch.setattr(eng, "_get_executor", lambda: _Inline())
    return eng


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_the_thinker_text_streams_one_fragment_per_token(monkeypatch):
    class _Runner:
        stop_tokens = {151645}
        _executor = None

        def busy(self):
            return False

        async def aiter_tokens(self, ids, **kw):
            for _t in [40, 41, 42]:
                yield _t

    eng = _engine(_FakeModel(codes=2), _Runner(), monkeypatch)

    async def run():
        return [x async for x in eng._iter_materialized([], "Ethan", 8)]

    texts = [d for k, d in _run(run()) if k == "text"]
    assert len(texts) >= 3 and "".join(texts).startswith("OPQ")


def test_a_gone_consumer_stops_the_thinker_row_and_closes_the_talker(monkeypatch):
    seen = {}

    class _Runner:
        stop_tokens = {151645}
        _executor = None

        def busy(self):
            return False

        async def aiter_tokens(self, ids, **kw):
            ev = kw["cancel_event"]
            n = 0
            try:
                while not ev.is_set() and n < 400:
                    n += 1
                    await asyncio.sleep(0.01)
                    yield 40
            # the row is told to stop (event) or the consumer task is cancelled: either ends the stream
            finally:
                seen["stopped_after"] = n

    eng = _engine(_FakeModel(codes=2), _Runner(), monkeypatch)

    async def run():
        agen = eng._iter_materialized([], "Ethan", 400)
        async for kind, _ in agen:
            if kind == "text":
                break
        await agen.aclose()
        await asyncio.sleep(0.3)

    _run(run())
    assert seen.get("stopped_after", 400) < 100


def test_the_end_token_comes_from_the_model_config(monkeypatch):
    model = _FakeModel(codes=2)
    model.config.im_end_token_id = 77

    class _Runner:
        stop_tokens = {77}
        _executor = None

        def busy(self):
            return False

        async def aiter_tokens(self, ids, **kw):
            for _t in [40, 77]:
                yield _t

    eng = _engine(model, _Runner(), monkeypatch)

    async def run():
        return [x async for x in eng._iter_materialized([], "Ethan", 8)]

    _run(run())
    assert eng._prev_text_ids == [40, 77]


def test_aclose_stops_the_engine_it_started():
    stopped = []

    class _Served:
        async def stop(self):
            stopped.append(True)

    eng = OmniEngine(model=_FakeModel(), processor=object(), runner=object())
    eng._served = _Served()
    _run(eng.aclose())
    assert stopped == [True] and eng.model is None and eng._served is None
    _run(eng.aclose())  # idempotent
    assert stopped == [True]


def test_per_frame_talker_yields_between_chunks_and_keeps_the_audio():
    """One ``next`` is one codec frame (idle ``None``) or one finished chunk: the MLX thread is held one Talker
    step at a time, and the audio is the same as the chunk-only stream."""

    def collect(per_frame):
        model = _FakeModel(codes=6)
        ids = [IM_START, USER, 9, IM_START, ASSIST]
        p = mx.array([ids])
        out = list(
            omni_talker.talker_audio_stream(
                model,
                p,
                p,
                mx.zeros((1, 5, D)),
                mx.zeros((1, 5, D)),
                speaker="Ethan",
                talker_max_new_tokens=6,
                talker_temperature=0.0,
                chunk_size=2,
                per_frame=per_frame,
            )
        )
        return out

    plain, framed = collect(False), collect(True)
    assert all(x is not None for x in plain)
    audio = [x for x in framed if x is not None]
    assert len(audio) == len(plain) and all(
        np.array_equal(np.array(a), np.array(b))
        for a, b in zip(audio, plain, strict=False)
    )
    assert any(x is None for x in framed) and len(framed) > len(plain)
