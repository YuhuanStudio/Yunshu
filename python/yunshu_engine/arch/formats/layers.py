"""The round driver's model layers, by (module, class): the selection order and the exclusive layers.

``order``: ``LayerRegistry.select`` tries them in this order (first whose ``supports`` holds). ``exclusive``: the
layers the generic layer refuses to serve (a model that must never run on it).
"""

from __future__ import annotations

from typing import Any

_FN = ("yunshu_engine.arch.qwen4.layer", "FlashNextLayer")
_PACKED = ("yunshu_engine.arch.qwen35.layer", "PackedLayer")

TABLE: dict[str, Any] = {
    "order": (
        _FN,
        _PACKED,
        ("yunshu_engine.round_driver.layer", "DenseLayer"),
        ("yunshu_engine.round_driver.layer", "GenericLayer"),
    ),
    "exclusive": (_FN,),
}
