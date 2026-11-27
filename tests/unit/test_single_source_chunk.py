"""HARN 436 (A-10): the round-driver prefill atom has one definition, round_driver/driver.py CHUNK."""

from yunshu_engine import engine, runner_build
from yunshu_engine.round_driver import driver


def test_engine_has_no_second_chunk_constant():
    assert not hasattr(engine, "ROUND_PREFILL_CHUNK")


def test_driver_chunk_is_the_prefill_atom():
    assert runner_build._round_prefill_chunk() == driver.CHUNK == 512
