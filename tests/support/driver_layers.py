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


def assert_no_row_state(driver) -> None:
    """No row left: no open window, no drafter table entry, no copy record and no head slot."""
    assert not driver.rows and not driver.batch.rows and not driver._pending_join
    assert driver.copy_rows is None or not driver.copy_rows.rows
    for batch in (driver.batch, driver.dflash):
        if batch is None:
            continue
        assert not getattr(batch, "windows", None), "a window stayed open"
        for name in (
            "rings",
            "hidden",
            "tails",
            "walk_rows",
            "prebuilt",
            "budgets",
            "stats",
            "_stash",
            "_pending",
        ):
            assert not getattr(batch, name, None), f"{name} kept a left row"
        copies = getattr(batch, "copy_rows", None)
        assert copies is None or not copies.rows, "copy records kept a left row"
    head = driver.head
    assert head is None or not getattr(head, "rows", None), "a head slot stayed taken"
