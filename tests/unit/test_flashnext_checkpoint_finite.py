"""Flash-Next rows MS-175a / MS-175b (tiny Qwen4-arch model, CPU by default; ``YUNSHU_TEST_GPU=1`` runs it on Metal under gpuq).

a. A prompt of any length in 1300..1500 (1397 is the one a production log once reported with a non-finite GDN state)
   publishes a checkpoint whose recurrent states are all finite, the publish gate rejects nothing, and the restored
   checkpoint serves the cold run's tokens.
b. 4 and 8 concurrent prefills of the tiny model finish (a deadlock used to leave the engine hung)."""

import faulthandler
import os
import sys
from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for

mx = pytest.importorskip("mlx.core")

from tests.support.round_driver_flashnext_support import make_tiny, run  # noqa: E402
from yunshu_engine.apc_manager import (  # noqa: E402
    YunshuAPCManager,
    recurrent_state_finite,
)
from yunshu_engine.batch_runner import BatchRunner, RunStats  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402

ON_GPU = os.environ.get("YUNSHU_TEST_GPU") == "1"
LENGTHS = [1300, 1396, 1397, 1398, 1500]


@pytest.fixture(autouse=True)
def _device(monkeypatch):
    previous = mx.default_device()
    if not ON_GPU:
        mx.set_default_device(mx.cpu)
    monkeypatch.setenv("YUNSHU_NEXT_TURN_PREFILL", "off")
    yield
    mx.set_default_device(previous)


class _Stop:
    def __init__(self):
        self.eos = set()

    def add_eos_token_ids(self, ids):
        self.eos |= set(ids or [])

    def __call__(self, token):
        return int(token) in self.eos


def _prompt(n, seed):
    return [1 + (seed * i + i // 7) % 60 for i in range(n)]


def _runner(lm):
    model = SimpleNamespace(
        language_model=lm, config=SimpleNamespace(image_token_index=None)
    )
    processor = SimpleNamespace(tokenizer=SimpleNamespace(stopping_criteria=_Stop()))
    mgr = YunshuAPCManager(
        num_blocks=256,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 128},
    )
    mgr._memory_headroom = lambda: 64 << 30
    runner = BatchRunner(model, processor, apc_manager=mgr, apc_semantic_hash=0)
    runner.driver = RoundDriver(
        model, layer=layer_for(model), apc=mgr, chunk=2048, stop_tokens=set()
    )
    return runner, mgr


@pytest.mark.parametrize("n", LENGTHS)
def test_a_checkpoint_at_n_tokens_has_finite_recurrent_state_and_restores(n):
    lm, _ = make_tiny()
    runner, mgr = _runner(lm)
    ids = _prompt(n, 5)
    cold, hit = [], []
    for out in (cold, hit):
        stats = RunStats()
        out.extend(
            runner.iter_tokens(ids, max_tokens=6, stats=stats, allow_draft=False)
        )
    assert not mgr.stats.rejects_by_reason.get("non_finite_state")
    assert mgr._exact_cache, "no checkpoint was published"
    for entry in list(mgr._exact_cache.values()):
        assert recurrent_state_finite(entry.prompt_cache), len(entry.token_ids)
    assert max(len(e.token_ids) for e in mgr._exact_cache.values()) >= n - 128
    assert hit == cold


@pytest.mark.parametrize("rows", [4, 8])
def test_b_concurrent_tiny_prefills_finish(rows):
    lm, _ = make_tiny()
    prompts = [_prompt(40 + 9 * i, 3 + i) for i in range(rows)]
    faulthandler.dump_traceback_later(120, exit=False, file=sys.stderr)
    try:
        out, driver = run(lm, prompts, max_tokens=6)
    finally:
        faulthandler.cancel_dump_traceback_later()
    assert not driver.busy()
    assert all(len(out[i]) == 6 for i in range(rows))
