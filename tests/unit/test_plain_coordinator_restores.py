"""A driver whose prefix cache is the plain upstream manager restores a stored prompt: what our own coordinator is told beside
the lookup is no argument of it. The other tests of such a driver run on the M5 only, where a broken lookup went unseen."""
# ruff: noqa: F811  (imported fixtures are used as test arguments)

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from tests.support.driver_layers import layer_for  # noqa: E402
from tests.support.round_driver_apc_support import _manager  # noqa: E402
from tests.support.round_driver_flashnext_support import (  # noqa: E402,F401
    cpu,
    fresh_replay_store,
    tiny,
)
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402


def _own():
    manager = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 256},
    )
    manager._memory_headroom = lambda: 64 << 30  # not the host's business here
    return manager


@pytest.mark.parametrize("new", [_manager, _own], ids=["upstream", "own"])
def test_a_repeated_prompt_is_restored(tiny, new):
    lm, _ = tiny
    driver = RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        stop_tokens=set(),
        chunk=128,
        apc=new(),
    )
    ids, hits, replies = [(7 * i + 11) % 60 for i in range(600)], [], []
    for turn in range(2):
        hits.append(driver.add(Request(ids, 6, handle=turn)))
        reply: list[int] = []
        while driver.busy():
            reply += [e.token for e in driver.step()]
        replies.append(reply)
    assert hits[0] == 0 and hits[1] >= 256
    assert len(replies[0]) == len(replies[1]) == 6 and replies[0][0] == replies[1][0]
