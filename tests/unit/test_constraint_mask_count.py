"""The fast constraint mask is counted once per request, not once per token."""

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.sampling_processors import ConstraintProcessor


class _Fast:
    def allowed_mask(self, tokenizer, vocab):
        return mx.array([True] + [False] * (vocab - 1))

    def advance_token(self, token):
        pass


def test_fast_mask_engagement_counts_one_per_request():
    engagement.reset()
    proc = ConstraintProcessor(_Fast(), tokenizer=None)
    logits = mx.zeros((4,))
    for token in range(3):
        out = proc.process_last_token(token, logits)
    assert out.tolist()[0] == 0.0 and out.tolist()[1] == float("-inf")
    assert engagement.snapshot()["grammar_mask_fast"]["count"] == 1
    other = ConstraintProcessor(_Fast(), tokenizer=None)
    other(mx.zeros((1,)), logits)
    assert engagement.snapshot()["grammar_mask_fast"]["count"] == 2


def test_round_driver_guide_counts_fast_mask_once_per_request():
    """The round driver masks through ConstraintGuide.mask(), not ConstraintProcessor."""
    from types import SimpleNamespace

    from yunshu_engine.constrained_spec import ConstraintGuide

    class _C(_Fast):
        def rollback(self):
            pass

    engagement.reset()
    proc = SimpleNamespace(_constraint=_C(), _tokenizer=None, _generated=[])
    guide = ConstraintGuide(proc, 8)
    for _ in range(3):
        guide.mask()
    assert engagement.snapshot()["grammar_mask_fast"]["count"] == 1
