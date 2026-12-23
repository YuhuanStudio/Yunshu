# ruff: noqa: F811
"""A streamed (layer-major) prefill step stores the checkpoints it snapshots inside the step even when the request ends at
its first token: DeepSeek-V4-Flash logged ``checkpoints [2048]`` and ``snapshots 0`` for every max_tokens=1 ask because the
store loop skipped a row that ``_emit`` had already finished, so no prompt over ~164 tokens was ever stored."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_vlm")

from tests.support.round_driver_apc_support import tiny  # noqa: E402,F401
from tests.support.round_driver_generic_support import (  # noqa: E402
    TinyLM,
    make,
    prompt,
    request,
    run,
    tokens,
)
from yunshu_engine import engagement, expert_stream  # noqa: E402


@pytest.fixture(autouse=True)
def _a_host_with_room(monkeypatch):
    """The prefix cache declines a store when the machine has no free memory (rightly): these tests are about the step's
    snapshots, so the reading is fixed instead of being whatever the machine running the suite has left."""
    from mlx_vlm import apc as upstream

    monkeypatch.setattr(upstream, "_free_ram_bytes", lambda: 64 << 30)


def _drops():
    return {
        k: v
        for k, v in engagement.snapshot().items()
        if k.startswith("apc_store_dropped")
    }


def _sequential_layer_major(fns, taps=None):
    """Stands in for the streamed pass on a model with no streamed layers: the spans run in order and each span's tap
    fires (all layers at once) before the next span, the contract ``expert_stream.layer_major`` keeps."""
    out = []
    for k, fn in enumerate(fns):
        out.append(fn())
        if taps and taps[k] is not None:
            taps[k](0, None)
    return out


def _driver(lm, apc, monkeypatch):
    monkeypatch.setattr(expert_stream, "layer_major", _sequential_layer_major)
    d = make(lm, chunk=16, apc=apc)
    d._streamed = True
    d.idle_budget = (
        1 << 20
    )  # the whole prompt is one step: the checkpoints lie inside it
    return d


def _apc():
    from yunshu_engine.apc_manager import YunshuAPCManager

    return YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 16},
    )


@pytest.mark.parametrize("n", [1, 4])
def test_a_snapshot_taken_inside_a_layer_major_step_is_stored_whatever_the_reply_length(
    monkeypatch, n
):
    lm = TinyLM()
    ids = prompt(70)
    apc = _apc()
    engagement.reset()
    before = expert_stream.LAYER_MAJOR["snapshots"]
    d = _driver(lm, apc, monkeypatch)
    first = tokens(run(d, [request(lm, ids, n=n, handle="a")]), "a")
    assert expert_stream.LAYER_MAJOR["snapshots"] > before, (
        "no checkpoint was snapshotted in the step"
    )
    assert apc._exact_cache, "the snapshots were not stored"
    # a restore from the stored checkpoint continues exactly like the fresh prefill
    d2 = _driver(lm, apc, monkeypatch)
    again = tokens(run(d2, [request(lm, ids, n=n, handle="b")]), "b")
    assert again == first
    assert _drops() == {}, "a planned checkpoint was dropped"


def test_a_planned_checkpoint_that_is_not_stored_is_counted_by_reason():
    from yunshu_engine.round_driver.driver import RoundDriver

    engagement.reset()
    it = type("It", (), {"end": 2048})()
    RoundDriver._store_dropped("row_finished", it)
    assert engagement.snapshot()["apc_store_dropped_row_finished"]["count"] == 1


def test_a_one_token_request_stores_its_checkpoints_on_the_packed_qwen35_layer_too(
    tiny,
):
    """The step-ending rule (not layer-major): a checkpoint ends the step, the row is still running, nothing is dropped."""
    from tests.support.driver_layers import layer_for
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, drafter = tiny
    doc = [(7 * i + 11) % 500 for i in range(700)]
    apc = _apc()
    engagement.reset()
    d = RoundDriver(
        lm, layer=layer_for(lm), drafter=drafter, stop_tokens=set(), chunk=128, apc=apc
    )
    d.add(Request(doc, 1, handle=0))
    while d.busy():
        d.step()
    d.flush_checkpoints()
    assert apc._exact_cache, "a one-token request stored no checkpoint"
    assert _drops() == {}
