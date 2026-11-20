"""O23-3: every processor combination the API can build is windowable, so a row carrying it drafts (penalties_in_spec@batch).

The only non-windowable processor is CustomLogitsProcessor (python API only: it reads the whole token history, so it decodes one token per
round by definition). Needs MLX arrays for the processors; runs on the M3 / M5, no model."""

import itertools

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.batch_runner import (  # noqa: E402
    CustomLogitsProcessor,
    TokenMaskProcessor,
    build_penalty_processors,
)
from yunshu_engine.round_driver.driver import (  # noqa: E402
    draft_penalty,
    generic_processors,
    windowable,
)

MASKS = [
    None,
    dict(suppress=[3, 4]),
    dict(eos_ids=[9], ignore_eos=True),
    dict(eos_ids=[9], min_tokens=4),
    dict(top_n_sigma=1.5),
    dict(suppress=[3], eos_ids=[9], min_tokens=2, ignore_eos=True, top_n_sigma=1.0),
]


@pytest.mark.parametrize(
    "rep,freq,pres,bias,mask",
    list(
        itertools.product(
            [None, 1.3], [0.0, 0.5], [0.0, 1.5], [None, {5: 1.0}], range(len(MASKS))
        )
    ),
)
def test_every_api_reachable_combination_is_windowable(rep, freq, pres, bias, mask):
    procs = build_penalty_processors(rep, freq, pres, bias)
    if MASKS[mask] is not None:
        procs = procs + [TokenMaskProcessor(**MASKS[mask])]
    assert windowable(procs)


def test_a_custom_processor_is_the_only_non_windowable_one():
    assert not windowable([CustomLogitsProcessor(lambda ids, logits: logits)])


def test_the_device_fast_path_takes_one_penalty_over_static_bans_only():
    pen = build_penalty_processors(None, 0.5, 1.5, None)
    assert draft_penalty(pen) is pen[0]
    assert draft_penalty(pen + [TokenMaskProcessor(suppress=[3])]) is pen[0]
    assert (
        draft_penalty(pen + [TokenMaskProcessor(min_tokens=3, eos_ids=[9])]) is None
    )  # windowed per row instead
    assert generic_processors(pen + [TokenMaskProcessor(min_tokens=3, eos_ids=[9])])
