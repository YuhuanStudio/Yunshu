"""Omni Thinker text streaming: one per-request detokenizer, streamed + tail == final text, O(n) work,
the stop-token trim applies to the stream, and a failing Thinker after a disconnect is retrieved."""

from __future__ import annotations

import asyncio
import gc
import threading
from types import SimpleNamespace

import pytest


def _ThinkerText(*a, **k):
    from yunshu_engine.omni_engine import _ThinkerText as T

    return T(*a, **k)


PIECES = {1: "Hello", 2: " ", 3: ".", 4: " world", 5: "<eos>"}


class CleanupDetok:
    """Its text is rewritten by cleanup (' .' -> '.') so an already-sent prefix can change."""

    def __init__(self):
        self.adds = 0
        self.resets = 0
        self.ids: list[int] = []
        self.offset = 0
        self.final = False

    def reset(self):
        self.resets += 1

    def add_token(self, t):
        self.adds += 1
        self.ids.append(t)

    def finalize(self):
        self.final = True

    @property
    def text(self):
        return "".join(PIECES[t] for t in self.ids).replace(" .", ".")

    @property
    def last_segment(self):
        # an incremental detokenizer only ever appends: it emits what it has not yet emitted
        t = self.text
        if t.endswith(" ") and not self.final:
            t = t[:-1]  # a real detokenizer holds a trailing space until the next piece
        seg, self.offset = t[self.offset :], len(t)
        return seg


def _proc():
    d = CleanupDetok()
    return SimpleNamespace(
        tokenizer=SimpleNamespace(detokenizer=d, all_special_ids=[])
    ), d


def test_streamed_plus_tail_is_final_and_work_is_linear():
    proc, d = _proc()
    ts = _ThinkerText(proc, stops={5})
    out = [ts.feed(t) for t in [1, 2, 3, 4, 5]]
    out.append(ts.finish())
    assert "".join(out) == d.text == "Hello. world"
    assert d.adds == 4  # the trimmed stop token was never fed; one add per kept token
    assert d.resets == 1


def test_stop_token_is_never_streamed():
    proc, d = _proc()
    ts = _ThinkerText(proc, stops={5})
    out = "".join([ts.feed(t) for t in [1, 4, 5]] + [ts.finish()])
    assert "<eos>" not in out and out == "Hello world"


def test_budget_ended_run_keeps_its_last_token():
    proc, _ = _proc()
    ts = _ThinkerText(proc, stops={5})
    assert "".join([ts.feed(t) for t in [1, 4]] + [ts.finish()]) == "Hello world"


def test_linear_decode_calls():
    proc, d = _proc()
    ts = _ThinkerText(proc, stops=set())
    for _ in range(500):
        ts.feed(1)
    ts.finish()
    assert d.adds == 500


def _engine():
    from yunshu_engine.omni_engine import OmniEngine

    mx = pytest.importorskip("mlx.core")
    eng = OmniEngine("/fake")
    proc, _ = _proc()
    proc.decode = lambda ids, **kw: "".join(PIECES[i] for i in ids)
    eng.processor = proc
    eng.model = SimpleNamespace(config=SimpleNamespace(im_end_token_id=5))

    class Runner:
        stop_tokens = {5}

        def busy(self):
            return False

        async def aiter_tokens(self, ids, cancel_event=None, **kw):
            yield 1
            yield 4
            while not cancel_event.is_set():
                await asyncio.sleep(0.01)
            raise RuntimeError("thinker blew up")

    eng._runner = Runner()
    eng._executor = SimpleNamespace(submit=lambda f, *a: None)
    eng._prepare_driver = lambda conv, **kw: (mx.array([[1]]), [1], None, None, None)

    async def aload():
        pass

    eng.aload = aload
    return eng


@pytest.mark.asyncio
async def test_thinker_failure_after_disconnect_is_retrieved():
    pytest.importorskip("mlx.core")
    import yunshu_engine.omni_engine as oe

    eng = _engine()
    loop = asyncio.get_running_loop()
    logged: list[dict] = []
    loop.set_exception_handler(lambda l, ctx: logged.append(ctx))
    # run the executor step inline
    eng._runner._executor = SimpleNamespace(
        submit=lambda f, *a: None,
    )

    async def fake_run_in_executor(ex, fn, *a):
        return fn(*a)

    loop.run_in_executor = fake_run_in_executor  # type: ignore[method-assign]
    gen = eng._iter_driver([{}], "spk", 8, threading.Event())
    first = await gen.__anext__()
    assert first[0] == "text"
    await gen.aclose()  # disconnect: the Thinker row is told to stop and then raises
    await asyncio.sleep(0.3)
    gc.collect()
    await asyncio.sleep(0.05)
    assert not [c for c in logged if "never retrieved" in str(c.get("message", ""))]
    assert oe is not None


class _HFStyleTokenizer:
    """A raw Hugging Face tokenizer as the Omni processor carries it: NO ``detokenizer`` attribute."""

    all_special_ids: list = []
    eos_token_id = None
    chat_template = None
    bos_token = None

    def __init__(self):
        self.decoded: list[list[int]] = []

    def decode(self, ids, **kw):
        ids = list(ids)
        self.decoded.append(ids)
        return "".join(PIECES.get(t, "") for t in ids)

    def apply_chat_template(self, *a, **k):
        return ""

    def get_vocab(self, *a, **k):
        return {v: k for k, v in PIECES.items()}

    def encode(self, text, **kw):
        return []

    def convert_ids_to_tokens(self, ids):
        return [PIECES[t] for t in ids]


def test_raw_hf_tokenizer_without_detokenizer_attribute():
    tok = _HFStyleTokenizer()
    assert not hasattr(tok, "detokenizer")
    ts = _ThinkerText(SimpleNamespace(tokenizer=tok), stops={5})
    out = [ts.feed(t) for t in [1, 2, 3, 4, 5]]
    out.append(ts.finish())
    assert "".join(out) == "Hello . world"  # stop token trimmed


def test_each_request_gets_its_own_detokenizer_for_raw_tokenizer():
    tok = _HFStyleTokenizer()
    proc = SimpleNamespace(tokenizer=tok)
    a, b = _ThinkerText(proc, stops=set()), _ThinkerText(proc, stops=set())
    assert a._detok is not b._detok


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False])
async def test_cache_store_off_reaches_the_thinker_row_through_its_event(store):
    pytest.importorskip("mlx.core")
    eng = _engine()
    events: list = []
    run = eng._runner.aiter_tokens

    def spy(ids, cancel_event=None, **kw):
        events.append(cancel_event)
        return run(ids, cancel_event=cancel_event, **kw)

    eng._runner.aiter_tokens = spy
    loop = asyncio.get_running_loop()

    async def fake_run_in_executor(ex, fn, *a):
        return fn(*a)

    loop.run_in_executor = fake_run_in_executor  # type: ignore[method-assign]
    gen = eng._iter_driver([{}], "spk", 8, threading.Event(), cache_store=store)
    await gen.__anext__()
    await gen.aclose()
    await asyncio.sleep(0.3)
    assert getattr(events[0], "cache_store", True) is store
