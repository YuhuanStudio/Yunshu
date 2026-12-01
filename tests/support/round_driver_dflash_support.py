"""Shared helpers of test_round_driver_dflash.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for

mx = pytest.importorskip("mlx.core")


def _draft(lm):
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    from yunshu_engine.arch.qwen35.dflash_tree import quantize_drafter

    cfg = DFlash2Config(
        hidden_size=int(lm.args.hidden_size),
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=512,
        mask_token_id=7,
        max_position_embeddings=4096,
        block_size=8,
        num_target_layers=len(lm.model.layers),
        target_layer_ids=[0, len(lm.model.layers) - 1],
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
        layer_types=["sliding_attention"] * 2,
        sliding_window=32,
    )
    d = DFlash2DraftModel(cfg)
    d.set_dtype(mx.bfloat16)
    quantize_drafter(d, group_size=64, bits=8)
    mx.eval(d.parameters())
    return d


@pytest.fixture(scope="module", autouse=True)
def restore_probe_lane_mode():
    # The probe enables a process-global kernel route for the tiny model.
    # A later module must see the mode it had before this module ran.
    from yunshu_engine.blocks import kv as ragged_kv

    previous = ragged_kv._STATE["dense_lane"]
    yield
    ragged_kv.set_dense_lane(previous)


@pytest.fixture(scope="module")
def target():
    from scripts.research.phaseb_verify import tiny

    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs lane-capable Metal")
    return tiny()[0]


def _no_credit(elapsed, was_decoding):
    """The decode credit after a prefill step is wall-clock service time (>= 75 ms): on a tiny model one step takes a millisecond, so the
    first row decodes its whole reply before the second row's prefill gets a step (steps < 100 trips, no round has two rows). These
    tests pin the step order: prefill and decode steps alternate, the same rounds every run."""


def _run(
    lm,
    prompts,
    *,
    draft,
    sampled=False,
    stagger=False,
    logprobs=True,
    backend=None,
    apc=None,
    tokens=12,
    guide_factory=None,
):
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    driver = RoundDriver(
        lm,
        layer=layer_for(lm),
        dflash_drafter=_draft(lm) if (draft if backend is None else backend) else None,
        chunk=16,
        apc=apc,
    )
    driver._credit_prefill = _no_credit
    output = [[] for _ in prompts]
    todo = list(enumerate(prompts))
    steps = 0
    while driver.busy() or todo:
        if todo and (not stagger or steps % 3 == 0):
            i, prompt = todo.pop(0)
            params = (
                SimpleNamespace(
                    temperature=1.0,
                    top_p=0.95,
                    top_k=20,
                    min_p=0.0,
                    xtc_probability=0.0,
                    seed=17 + prompt[0],
                )
                if sampled
                else None
            )
            driver.add(
                Request(
                    prompt,
                    tokens,
                    sampling=params,
                    handle=i,
                    logprobs=logprobs,
                    top_logprobs=2,
                    draft=draft,
                    guide=guide_factory() if guide_factory else None,
                )
            )
        for event in driver.step():
            output[event.handle].append((event.token, event.logprob))
        steps += 1
        assert steps < 100
    return output, driver
