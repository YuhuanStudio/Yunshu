"""The dense family as a FamilyAdapter (MODM M-1, DESIGN section 1): the layer stages as functions.

Every stage but ``decode_set`` is the generic
family's (the dense layer is the generic layer's prefill / APC / row state); the decoding rows run one forward on
ragged slot KV through ``dense.DenseBatch``. Each stage takes the layer first and reads the bound model as
``layer.lm``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from yunshu_engine.arch.adapter import FamilyAdapter
from yunshu_engine.arch.generic import adapter as generic_adapter
from yunshu_engine.round_driver.layer import SCORING_SPAN


def decode_set(layer: Any, kv_format: str, dflash: Any = None) -> Any:
    from yunshu_engine.round_driver import dense

    return dense.DenseBatch(layer.lm, kv_format)


def supports(lm: Any) -> bool:
    from yunshu_engine.round_driver import dense

    return dense.supports(lm) and dense.rows_exact(lm)


STAGES = dataclasses.replace(generic_adapter.ADAPTER.stages, decode_set=decode_set)

ADAPTER = FamilyAdapter(
    name="dense",
    arch="dense",
    binds=frozenset({("attention", "plain_gqa"), ("mlp", "swiglu_dense")}),
    probe=supports,
    stages=STAGES,
    init=generic_adapter.ADAPTER.init,
    aligned_spans=False,
    inline_tail_why="no tail pass exists: the prefill is not split-invariant, so spans are the absolute atom grid and a checkpoint is a grid point (one span per atom, nothing after it is run apart)",
    scoring_span=SCORING_SPAN,
    exclusive=False,
)
