"""A real ``BatchRunner`` on the generic round-driver layer over a tiny real model: the path every family takes
now that the stock runner is gone. Same call shape as the ``BatchRunner`` constructor the old tests used."""

from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.round_driver.driver import RoundDriver


def driver_runner(
    model, processor=None, apc_manager=None, apc_semantic_hash=None, **kw
):
    runner = BatchRunner(
        model,
        processor,
        apc_manager=apc_manager,
        apc_semantic_hash=apc_semantic_hash,
        **kw,
    )
    from tests.support.driver_layers import layer
    from yunshu_engine.round_driver.layer import language_model

    runner.driver = RoundDriver(
        model,
        layer=layer("generic", language_model(model)),
        apc=apc_manager,
        chunk=2048,
        stop_tokens=set(),
    )
    return runner
