"""The layer a test's bare ``RoundDriver`` gets: the driver's old default rule, unchanged.

``RoundDriver`` takes its layer as a required keyword. A test that used to build a driver without one passes
``layer=layer_for(model)``: Flash-Next when the model is Flash-Next, else packed, as the driver's old default did.
A test that means another layer passes that layer explicitly.
"""

from typing import Any


def layer(name: str, lm: Any, **kw: Any) -> Any:
    """A ComposedLayer of the registry adapter called ``name`` ("qwen3_5", "flash_next", "generic", "dense")."""
    from yunshu_engine.arch import registry
    from yunshu_engine.round_driver.composed import ComposedLayer

    return ComposedLayer(registry.adapter(name), lm, **kw)


def layer_for(model: Any) -> Any:
    from yunshu_engine.arch import registry
    from yunshu_engine.round_driver.layer import language_model

    lm = language_model(model)
    if registry.adapter("flash_next").probe(lm):
        return layer("flash_next", lm)
    return layer("qwen3_5", lm)
