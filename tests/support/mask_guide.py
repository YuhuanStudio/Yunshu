"""A grammar stand-in for the mask tests of the round driver's layers."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.constrained_spec import ConstraintGuide  # noqa: E402


class MaskGuide:
    """A grammar stand-in with a real, state-dependent bitmask: after ``g`` fed tokens the allowed set
    is every token ``t`` with ``(t + g) % 4 != 0``. Masks are never singletons, so no forced window runs."""

    constrained = True
    plan = ConstraintGuide.plan

    def __init__(self, vocab=512):
        self.vocab = vocab
        self.words = (vocab + 31) // 32
        self.at = 0
        self.fault = None

    @staticmethod
    def allowed(token, at):
        return (token + at) % 4 != 0

    def arms(self, token):
        return False

    def checkpoint(self):
        return self.at

    def restore(self, cp):
        self.at = cp

    def mask(self):
        bits = np.zeros(self.words * 32, dtype=np.uint8)
        bits[: self.vocab] = (np.arange(self.vocab) + self.at) % 4 != 0
        return np.packbits(bits, bitorder="little").view(np.int32)

    def feed(self, token):
        assert self.allowed(token, self.at), (
            f"masked token {token} emitted at {self.at}"
        )
        self.at += 1
        return True
