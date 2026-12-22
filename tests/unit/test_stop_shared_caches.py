"""Stopping one engine must not disturb another that is serving (review H15).

The prompt-end replay store belongs to the process: a clear() on the event loop could land between another engine's
lookup and restore (KeyError, every running request of that engine failed).
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.arch.qwen4.kernels import qwen4_gdn
from yunshu_engine.engine import Engine
from yunshu_engine.round_driver import replay


def _engine(executor, lm, forgotten):
    engine = Engine.__new__(Engine)
    engine._executor = executor
    engine._running, engine._model = True, SimpleNamespace(language_model=lm)
    engine._apc_backend = None
    engine._batch_runner = SimpleNamespace(
        drafter=None, head_drafter=None, driver=None, close=lambda: None
    )
    engine._family_hooks = lambda: SimpleNamespace(
        forget=lambda module: forgotten.append(threading.current_thread().name)
    )
    engine._text_prompt_cache = {}
    engine.has_active_requests = lambda: False
    engine._cleanup_temp_files = lambda: None
    return engine


def test_one_engine_stops_while_another_restores():
    lm_a, lm_b = object(), object()
    entry = replay.Entry(0, 1, [], None, [], 1)
    key_a, key_b = (id(lm_a), False, "p"), (id(lm_b), False, "p")
    executor = ThreadPoolExecutor(1, thread_name_prefix="mlx-test")
    looked_up, go = threading.Event(), threading.Event()
    forgotten: list[str] = []

    def serve_b():
        found = replay._STORE[key_b]
        looked_up.set()
        assert go.wait(10)
        replay.restore(found, key_b, [])

    async def run():
        serving = executor.submit(serve_b)
        assert looked_up.wait(10)
        threading.Timer(0.3, go.set).start()
        await _engine(executor, lm_a, forgotten).stop()
        serving.result(10)

    replay.clear()
    replay._STORE[key_a], replay._STORE[key_b] = entry, entry
    try:
        asyncio.run(run())
        assert list(replay._STORE) == [key_b]  # the other engine keeps its block
        assert forgotten and all(n.startswith("mlx-test") for n in forgotten)
    finally:
        replay.clear()
        executor.shutdown()


class _Layer:
    def modules(self):
        return [self]


def test_stacked_recurrent_states_go_with_their_layers():
    mine, other = _Layer(), _Layer()
    qwen4_gdn._STACKS[id(mine)] = {}
    qwen4_gdn._STACKS[id(other)] = {}
    try:
        qwen4_gdn.forget(mine)
        assert id(mine) not in qwen4_gdn._STACKS and id(other) in qwen4_gdn._STACKS
    finally:
        qwen4_gdn._STACKS.pop(id(other), None)


def test_token_table_identity_follows_the_eos_token():
    from yunshu_engine import tool_call_grammar as tcg

    class Tok:
        eos_token_id = 1
        backend_tokenizer = SimpleNamespace(to_str=lambda: "v")

        def __len__(self):
            return 3

    tok = Tok()
    first = tcg._tokenizer_identity(tok)
    tok.eos_token_id = 2
    assert tcg._tokenizer_identity(tok) != first
