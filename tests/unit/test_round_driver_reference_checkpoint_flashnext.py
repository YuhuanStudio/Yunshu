"""Flash-Next / Qwen4 rows (QSAKVCache with the indexer's keys, recurrent states, the MTP head's cache): a reference checkpoint serves what a copied one does,
and a repeated prompt that hits it equals the cold run token for token (tiny model on CPU)."""

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for

mx = pytest.importorskip("mlx.core")

from tests.support.round_driver_flashnext_support import make_tiny  # noqa: E402
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402
from yunshu_engine.batch_runner import BatchRunner, RunStats  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402

PROMPT = [1 + (5 * i) % 60 for i in range(300)]


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    previous = mx.default_device()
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


def _session(min_gb):
    from yunshu_engine import engagement, settings

    lm, head = make_tiny()
    model = SimpleNamespace(
        language_model=lm, config=SimpleNamespace(image_token_index=None)
    )
    processor = SimpleNamespace(tokenizer=SimpleNamespace(stopping_criteria=_Stop()))
    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 128},
    )
    mgr._memory_headroom = lambda: 64 << 30
    runner = BatchRunner(model, processor, apc_manager=mgr, apc_semantic_hash=0)
    runner.driver = RoundDriver(
        model, layer=layer_for(model), apc=mgr, chunk=2048, stop_tokens=set()
    )
    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", min_gb)
    try:
        before = engagement.snapshot().get("apc_reference_capture", {}).get("count", 0)
        outs, cached = [], []
        for _ in range(2):
            stats = RunStats()
            outs.append(
                list(
                    runner.iter_tokens(
                        PROMPT, max_tokens=6, stats=stats, allow_draft=False
                    )
                )
            )
            cached.append(int(stats.cached_tokens or 0))
        captured = (
            engagement.snapshot().get("apc_reference_capture", {}).get("count", 0)
            - before
        )
        return outs, cached, captured
    finally:
        settings.clear_overrides()


def test_a_reference_checkpoint_serves_what_a_copied_one_does_on_the_qsa_layout():
    copied, hit_copied, n_copied = _session(0.0)
    referenced, hit_referenced, n_referenced = _session(1e-9)
    assert n_copied == 0
    assert hit_copied[1] > 0
    assert hit_referenced[1] == hit_copied[1]
    assert referenced == copied
    assert referenced[1] == referenced[0]  # APC hit == cold
    # whether the layer republishes (slot decode) decides if the reference path could run at all: said out loud, not silently skipped
    assert n_referenced >= 1, (
        "the Flash-Next layer did not take a reference checkpoint (see _republishes / apc_reference.census)"
    )


def test_a_turn_that_resumed_from_a_reference_entry_leaves_the_state_for_the_next_turn(
    monkeypatch,
):
    """A follow-up shorter than one checkpoint grid step plans no checkpoint of its own: if the entry it resumed from is gone by the end of the
    turn (the prefill reserve of a long prompt evicts it), the state is republished from the row's own buffers so the third turn still hits."""
    from yunshu_engine import engagement, settings

    lm, head = make_tiny()
    model = SimpleNamespace(
        language_model=lm, config=SimpleNamespace(image_token_index=None)
    )
    processor = SimpleNamespace(tokenizer=SimpleNamespace(stopping_criteria=_Stop()))
    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 128},
    )
    mgr._memory_headroom = lambda: 64 << 30
    runner = BatchRunner(model, processor, apc_manager=mgr, apc_semantic_hash=0)
    runner.driver = RoundDriver(
        model, layer=layer_for(model), apc=mgr, chunk=2048, stop_tokens=set()
    )
    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 1e-9)
    try:
        outs, cached = [], []
        for k in range(3):
            stats = RunStats()
            ids = (
                PROMPT + [5 + k, 6 + k, 7 + k][:k]
            )  # turn 2 and 3 extend the prompt by a few tokens
            if k == 1:
                real = mgr.holds_exact
                monkeypatch.setattr(
                    mgr, "holds_exact", lambda *a, **kw: False
                )  # the entry the turn resumed from is gone
            outs.append(
                list(
                    runner.iter_tokens(
                        ids, max_tokens=4, stats=stats, allow_draft=False
                    )
                )
            )
            if k == 1:
                monkeypatch.setattr(mgr, "holds_exact", real)
            cached.append(int(stats.cached_tokens or 0))
        assert cached[1] > 0 and cached[2] > 0  # the third turn still hits
        before = (
            engagement.snapshot().get("apc_reference_checkpoint", {}).get("count", 0)
        )
        assert before >= 2
    finally:
        settings.clear_overrides()
