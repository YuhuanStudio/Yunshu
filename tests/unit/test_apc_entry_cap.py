"""A warm prompt's checkpoint outlives a burst of small requests: the entry count must not be what evicts a large, valuable checkpoint.

The paired-speed A/A of the 27B and Flash-Next servers (fv2-aa-*-1201) lost the 8K warm checkpoint after about a dozen small requests
(each decode sample and each cold 1K / 8K prompt stores one or two checkpoints): a cap of 16 entries made the least recently used
one, the 8K checkpoint, the victim although the byte budget (32 GiB) held a thousand times more.
"""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def test_a_warm_checkpoint_survives_a_burst_of_small_requests():
    manager = _mgr()
    warm = list(range(1, 513))
    assert manager.store_exact_cache(warm, _cache(512), extra_hash=7)
    for i in range(40):  # distinct small prompts: nothing in common with the warm one
        small = [10_000 + i * 100 + k for k in range(64)]
        assert manager.store_exact_cache(small, _cache(64), extra_hash=7)
    assert manager.holds_exact(warm, 7), (
        "the byte budget was nowhere near full, yet the warm checkpoint was evicted"
    )
