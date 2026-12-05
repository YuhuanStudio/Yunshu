"""C32: the anchor byte budget drops a RAM anchor only when an SSD copy can restore it.

The budget evicts an anchor's RAM entry and keeps it registered, on the premise that its SSD copy restores it. When the SSD tier skipped the
write (the disk below the cache reserve: P5Plus 94 % full, reserve 93.2 GiB) the anchor was gone everywhere: Flash-Next, an 8K repeat prompt,
cached_tokens 0, "APC anchors: dropped 2 over the 1024 MiB budget".
"""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import KVCache  # noqa: E402

import yunshu_engine.apc_manager as am  # noqa: E402
from tests.support.apc_write_behind_support import _disk_mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def big(n: int, width: int = 64):
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, n, width)), mx.ones((1, 1, n, width)))
    mx.eval(kv.keys, kv.values)
    return [kv]


def two_requests(manager, prompt):
    """request 1 stores two checkpoints, request 2's reply cache supersedes them: both become anchors"""
    early, end = prompt[:2048], prompt[:6000]
    reply = prompt[:6000] + [9001, 9002, 9003, 9004]
    assert manager.store_exact_cache(early, big(2048), extra_hash=7)
    assert manager.store_exact_cache(end, big(6000), extra_hash=7)
    manager.begin_request()
    assert manager.store_exact_cache(reply, big(6004), extra_hash=7, _any_length=True)
    return early, end


def test_an_anchor_whose_ssd_write_was_refused_stays_in_ram(tmp_path, monkeypatch):
    monkeypatch.setattr(am, "ANCHOR_BUDGET_MAX_BYTES", 2 << 20)
    manager = _disk_mgr(tmp_path, persist_on_store=True)
    # the disk is under the cache reserve: every write is skipped
    manager.disk._write_payload = lambda *a, **k: False
    prompt = list(range(1, 6101))
    early, _ = two_requests(manager, prompt)
    manager.disk.flush()
    manager.enforce_anchor_budget()
    assert manager.holds_exact(early, 7), (
        "an anchor with no SSD copy was dropped over the byte budget: it is lost everywhere"
    )


def test_an_anchor_with_an_ssd_copy_is_still_dropped_from_ram_over_the_budget(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(am, "ANCHOR_BUDGET_MAX_BYTES", 2 << 20)
    manager = _disk_mgr(tmp_path, persist_on_store=True)
    prompt = list(range(1, 6101))
    early, _ = two_requests(manager, prompt)
    manager.disk.flush()
    manager.enforce_anchor_budget()
    assert not manager.holds_exact(early, 7), (
        "the budget no longer sheds anchors the SSD can restore"
    )
