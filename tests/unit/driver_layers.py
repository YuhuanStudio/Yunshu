"""The layer a test's bare ``RoundDriver`` gets: the old ``default_layer`` rule, unchanged.

``RoundDriver`` takes its layer as a required keyword. A test that used to build a driver without one passes
``layer=layer_for(model)``: Flash-Next when the model is Flash-Next, else packed, as the driver's old default did.
A test that means another layer passes that layer explicitly.
"""

from typing import Any


def layer_for(model: Any) -> Any:
    from yunshu_engine.arch.qwen4.layer import FlashNextLayer
    from yunshu_engine.arch.qwen35.layer import PackedLayer
    from yunshu_engine.round_driver.layer import language_model

    lm = language_model(model)
    if FlashNextLayer.supports(lm):
        return FlashNextLayer(lm)
    return PackedLayer(lm)
