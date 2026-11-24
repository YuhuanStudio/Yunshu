"""Shared helpers of test_round_driver_ngram.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

from tests.support.shared_round_driver_generic import prompt_kwargs
from yunshu_engine.round_driver import driver as drv  # noqa: E402


class Handle:
    def __init__(self):
        self.stats = SimpleNamespace(
            spec_drafted=0, spec_accepted=0, spec_rounds=0, spec_mode=None
        )


def handle():
    return Handle()


def req(lm, ids, n=40, h=None, ngram=True, **kw):
    return drv.Request(
        ids,
        n,
        handle=h if h is not None else handle(),
        prompt_kwargs=prompt_kwargs(lm, ids),
        draft=False,
        ngram=ngram,
        **kw,
    )
