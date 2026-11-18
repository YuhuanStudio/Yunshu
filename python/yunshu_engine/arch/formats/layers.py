"""The round driver's model layers, by (module, class): selection order, the layers a bare driver tries, and its fallback.

``order``: ``LayerRegistry.select`` tries them in this order (first whose ``supports`` holds). ``default``: the layers
``default_layer`` tries first. ``fallback``: the layer it takes when none of those supports the model.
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
    "default": (_FN,),
    "fallback": (_PACKED,),
}
