"""Shared helpers of test_round_driver_flashnext.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

from tests.support.driver_layers import layer_for

mx = pytest.importorskip("mlx.core")

from types import SimpleNamespace  # noqa: E402

from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

PROMPTS = [
    [1 + (5 * i) % 60 for i in range(18)],
    [3 + (7 * i) % 58 for i in range(11)],
    [2 + (3 * i) % 61 for i in range(23)],
]

CHUNK = 8


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


@pytest.fixture(autouse=True)
def fresh_replay_store():
    """The tail replay store is process-global: leave nothing of these tiny models behind."""
    from yunshu_engine.round_driver import replay

    replay.clear()
    yield
    replay.clear()


def make_tiny():
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
        Qwen4ExpMTPDraftModel,
    )
    from scripts.research.phaseb_verify import native_tiny
    from scripts.research.qwen4_mtp_probe import tiny_config

    from yunshu_engine.arch.qwen4.mtp import load_native_head

    lm = native_tiny()
    mx.random.seed(5)
    ref = Qwen4ExpMTPDraftModel(
        Qwen4ExpMTPConfig.from_dict({"text_config": tiny_config()})
    )
    head = load_native_head(
        {"text_config": tiny_config()}, dict(tree_flatten(ref.parameters()))
    )
    mx.eval(head.parameters())  # float32: CPU gather_mm takes nothing else
    return lm, head


@pytest.fixture(scope="module")
def tiny():
    return make_tiny()


def run(model, ids_list, *, head=None, join_after=None, max_tokens=10):
    """Drive the rows to completion; returns each row's tokens (and the driver)."""
    driver = RoundDriver(
        SimpleNamespace(language_model=model),
        layer=layer_for(SimpleNamespace(language_model=model)),
        drafter=head,
        plain_verify=head is None,
        stop_tokens=set(),
        chunk=CHUNK,
        max_draft=1,
    )
    out = {i: [] for i in range(len(ids_list))}
    pending = list(enumerate(ids_list))
    steps = 0
    while pending or driver.busy():
        while pending and (join_after is None or steps >= join_after[pending[0][0]]):
            i, ids = pending.pop(0)
            driver.add(Request(ids, max_tokens, handle=i))
        for event in driver.step():
            if event.token is not None:
                out[event.handle].append(int(event.token))
        steps += 1
        assert steps < 400
    return out, driver


# ── media prompts (prompt embeddings + mRoPE positions + a per-row decode offset) ───────────────
def _media_request(lm, ids, shift=0, handle=0, max_tokens=10):
    emb = lm.model.embed_tokens(mx.array(ids, dtype=mx.int32))
    pos = mx.broadcast_to(
        (mx.arange(len(ids), dtype=mx.int32) + shift)[None], (3, len(ids))
    )
    return Request(
        ids, max_tokens, handle=handle, embeds=emb, position_ids=pos, rope_delta=shift
    )


def run_requests(lm, requests, *, head=None, dflash=None):
    driver = RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        drafter=head,
        dflash_drafter=dflash,
        plain_verify=head is None and dflash is None,
        stop_tokens=set(),
        chunk=CHUNK,
        max_draft=1,
    )
    out = {r.handle: [] for r in requests}
    for r in requests:
        driver.add(r)
    for _ in range(400):
        if not driver.busy():
            break
        for e in driver.step():
            if e.token is not None:
                out[e.handle].append(int(e.token))
    assert not driver.busy()
    return out, driver
