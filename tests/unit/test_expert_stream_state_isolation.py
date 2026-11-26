"""Streaming is a property of a model, not of the process: a test (or a server) that attached expert streaming to one model
must not make a later, resident model look streamed. A process-global counter once did, and the round driver then ran
test_round_driver's step-shape tests layer-major in -n 8 suite order (the first test below plays the attaching test, the
second the test that follows it in the same worker)."""

from tests.support.expert_stream_support import Model, _build, _build_streamed
from yunshu_engine import expert_stream as es


def test_a_test_that_attaches_expert_streaming(tmp_path):
    _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    model = Model(streamed)
    arenas = es.attach(model, tmp_path, 4)
    assert es.streams(model)
    es.release(arenas)


def test_the_next_test_starts_with_no_model_streaming_experts(tmp_path):
    resident = Model(_build(tmp_path))
    assert not es.streams(resident)
    assert not hasattr(es, "_ATTACHED") and not hasattr(es, "active")
