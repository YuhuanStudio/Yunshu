"""A test that attaches expert streaming must not leave ``expert_stream.active()`` true for the tests after it in the same
worker: the round driver goes layer-major when it is, and test_round_driver's step-shape tests then failed only in -n 8 suite order
(the first test below plays the attaching test, the second the test that follows it)."""

from tests.unit.test_expert_stream import Model, _build, _build_streamed

from yunshu_engine import expert_stream as es


def test_a_test_that_attaches_expert_streaming(tmp_path):
    _build(tmp_path)
    streamed = _build_streamed(tmp_path)
    es.attach(Model(streamed), tmp_path, 4)
    assert es.active()


def test_the_next_test_starts_with_no_model_streaming_experts():
    assert not es.active()

