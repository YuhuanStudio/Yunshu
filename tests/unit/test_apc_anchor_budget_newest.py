"""C29: the anchor byte budget never evicts the checkpoint a request has just stored.

Flash-Next (a hybrid model whose 30K checkpoint owns about 1 GB and shares no K/V views) kept restoring an earlier grid checkpoint of a
resent 30K prompt (28672 of 29975, then 0 in the paired-speed A/A): after the first request's reply cache superseded the prompt-end
checkpoint it stayed registered as an anchor, so each time the same prompt stored it again the 1 GiB anchor budget counted the new,
newest entry as an anchor and dropped it ("APC anchors: dropped 1 over the 1024 MiB budget") before any request could restore it.
"""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import KVCache  # noqa: E402

import yunshu_engine.apc_manager as am  # noqa: E402
from tests.support.apc_manager_support import _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def big(n: int, width: int = 64):
    """A plain KV cache of n tokens that owns n * width * 8 bytes (nothing shared with another entry)."""
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, n, width)), mx.ones((1, 1, n, width)))
    mx.eval(kv.keys, kv.values)
    return [kv]


def test_the_checkpoint_a_request_just_stored_survives_the_anchor_budget(monkeypatch):
    monkeypatch.setattr(am, "ANCHOR_BUDGET_MAX_BYTES", 2 << 20)
    manager = _mgr()
    prompt = list(range(1, 6101))
    early, end = prompt[:2048], prompt[:6000]
    reply = prompt[:6000] + [9001, 9002, 9003, 9004]
    # request 1: its checkpoints, then its reply cache (the longest entry) supersedes both: they become anchors
    assert manager.store_exact_cache(early, big(2048), extra_hash=7)
    assert manager.store_exact_cache(end, big(6000), extra_hash=7)
    # the reply cache is stored by a later request generation than the checkpoints it supersedes
    manager.begin_request()
    assert manager.store_exact_cache(reply, big(6004), extra_hash=7, _any_length=True)
    manager.begin_request()
    # request 2 is the same prompt: whatever the budget dropped, it stores its prompt-end checkpoint again
    assert manager.store_exact_cache(end, big(6000), extra_hash=7)
    assert manager.holds_exact(end, 7), (
        "the newest checkpoint was evicted as an anchor over the budget"
    )


def test_the_prompt_end_checkpoint_survives_its_own_reply_cache_over_the_budget(
    monkeypatch,
):
    """A re-ask of a prompt restores its prompt-end checkpoint, not the reply cache (that continues the reply): the supersede keeps it as the
    retry anchor, and the anchor byte budget must not drop that one (Flash-Next 30K: 28672 restored instead of 29952 after every reply)."""
    monkeypatch.setattr(am, "ANCHOR_BUDGET_MAX_BYTES", 2 << 20)
    manager = _mgr()
    prompt = list(range(1, 6101))
    early, end = prompt[:2048], prompt[:6000]
    reply = prompt[:6000] + [9001, 9002, 9003, 9004]
    assert manager.store_exact_cache(early, big(2048), extra_hash=7)
    assert manager.store_exact_cache(end, big(6000), extra_hash=7)
    manager.begin_request()
    assert manager.store_exact_cache(reply, big(6004), extra_hash=7, _any_length=True)
    assert manager.holds_exact(end, 7), (
        "the retry anchor (the prompt-end checkpoint) was dropped by the anchor budget"
    )
