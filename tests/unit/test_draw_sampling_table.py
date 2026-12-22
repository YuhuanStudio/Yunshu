"""Every sampling parameter, in every combination, reaches the token on every token-selection path.

Table-driven: the row is built with the flags ``RoundDriver.add`` sets (the same predicates), its token is compared with a
reference that applies every processor in list order, and the logits favour every banned id so a dropped ban shows.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
pytest.importorskip("llguidance")

sys.path.insert(0, str(Path(__file__).parent))
from tests.support.driver_window_processors_support import PROMPT, V  # noqa: E402
from yunshu_engine import batch_runner as vbr  # noqa: E402
from yunshu_engine import keyed_sampling as ks  # noqa: E402
from yunshu_engine.arch.qwen35.tree_verify import TreeShape  # noqa: E402
from yunshu_engine.round_driver import contracts  # noqa: E402
from yunshu_engine.round_driver.driver import (  # noqa: E402
    RoundDriver,
    _Row,
    draft_penalty,
    generic_processors,
)

SUPPRESSED, EOS, BIASED = 3, 2, 9
GEN = [30, 31, 32]
# presence, frequency, repetition, logit_bias, suppress, ignore_eos, min_tokens
TABLE = list(
    itertools.product(
        [0.0, 1.5],
        [0.0, 0.5],
        [1.0, 1.3],
        [None, {BIASED: 60.0}],
        [False, True],
        [False, True],
        [0, 6],
    )
)


def _processors(pres, freq, rep, bias, suppress, ignore_eos, min_tokens):
    procs = vbr.build_penalty_processors(rep, freq, pres, bias)
    if suppress or ignore_eos or min_tokens:
        procs = [
            *procs,
            vbr.TokenMaskProcessor(
                suppress=[SUPPRESSED] if suppress else None,
                eos_ids=[EOS],
                ignore_eos=ignore_eos,
                min_tokens=min_tokens,
            ),
        ]
    return procs


def _flags(path, procs, keyed):
    """``row.penalty`` / ``row.generic`` as ``RoundDriver.add`` sets them for this path."""
    drafting = path in ("mtp", "dflash", "guided")
    fast = drafting or keyed or path == "ngram"
    penalty = draft_penalty(procs) if fast else None
    generic = False
    if fast and generic_processors(procs, path == "guided", False):
        generic = True
        penalty = next((p for p in procs if hasattr(p, "window_row")), None)
    return penalty, generic


class _OpenGuide:
    """Allows everything: the guided path without a mask of its own."""

    words = (V + 31) // 32
    constrained = True
    fault = None

    def mask(self):
        return np.full(self.words, -1, dtype=np.int32)

    def plan(self, drafts, n):
        return np.full((n, self.words), -1, dtype=np.int32)


def _row(path, params, procs, sampler, generated):
    penalty, generic = _flags(path, procs, sampler is not None)
    gen = GEN[:generated]
    row = _Row(
        req=SimpleNamespace(
            guide=_OpenGuide() if path == "guided" else None,
            processors=procs,
            logprobs=False,
            top_logprobs=0,
            sampling=params,
            ids=list(PROMPT),
        ),
        cache=None,
        mtp_cache=None,
        pending=gen[-1] if gen else None,
        generated=len(gen),
        context=list(PROMPT) + gen,
        generic=generic,
        penalty=penalty,
        keyed=sampler,
    )
    for p in procs:  # what earlier draws counted
        if hasattr(p, "window_row"):
            p._counts(V)
            p.commit_tokens(gen[:-1])
    return row


def _logits(seed):
    mx.random.seed(seed)
    lg = mx.random.normal((1, V)) * 2
    lg[0, SUPPRESSED] = 40.0
    lg[0, EOS] = 39.0
    lg[0, BIASED] = -20.0
    return lg


def _reference(combo, sampler, generated, lg):
    procs = _processors(*combo)
    gen = GEN[:generated]
    for p in procs:
        if hasattr(p, "window_row"):
            p._counts(V)
            p.commit_tokens(gen[:-1])
    want = contracts.window_processed(
        procs,
        lg,
        list(PROMPT) + gen,
        generated,
        [gen[-1]] if gen else None,
    )
    if sampler is None:
        return int(mx.argmax(want - mx.logsumexp(want), axis=-1).item())
    from yunshu_engine.blocks.head import draw_logits, row_logprobs

    lp = row_logprobs(draw_logits(want))
    return int(sampler.sample_positions(lp, [generated]).item())


# n-gram rows are greedy only (RoundDriver.ngram_ok), so that pair does not exist
@pytest.mark.parametrize(
    ("path", "sampled"),
    [
        pytest.param(p, s, id=f"{p}-{'sampled' if s else 'greedy'}")
        for p in ("plain", "mtp", "ngram", "guided", "dflash")
        for s in (False, True)
        if not (p == "ngram" and s)
    ],
)
def test_every_combination_is_applied(path, sampled):
    params = (
        vbr.RowParams(temperature=0.8, top_p=1.0, top_k=0, min_p=0.0)
        if sampled
        else None
    )
    sampler = ks.KeyedSampler(params, 99) if sampled else None
    driver = object.__new__(RoundDriver)
    driver.dflash = None
    driver.lm = None
    wrong = []
    for combo, generated in itertools.product(TABLE, (0, 3)):
        lg = _logits(generated + 1)
        row = _row(path, params, _processors(*combo), sampler, generated)
        want = _reference(combo, sampler, generated, lg)
        if path == "dflash":
            if generated == 0:
                continue  # the first token of a row is drawn by ``_draw`` (the plain cases)
            if row.generic:
                drawn = contracts.window_processed(
                    row.req.processors,
                    lg,
                    row.context,
                    row.generated,
                    [row.pending],
                    [-1],
                )
                penalty = None
            else:
                drawn = contracts.static_rows(
                    row.req.processors, row.penalty, row.generated, lg
                )
                penalty = row.penalty
            tok, _ = ks.tree_target_rows(
                drawn[None],
                TreeShape([-1]),
                row.generated,
                sampler,
                None,
                penalty,
                mx.array([row.pending], dtype=mx.int32),
            )
        else:
            kind = "d" if generated else "p"
            item = contracts.Item(kind, row, None, len(PROMPT) - 1, len(PROMPT), 0, 1)
            ((_, tok, _),) = driver._draw([item], None, target_logits=lg)
        got = int(tok.reshape(-1)[0].item())
        if got != want:
            wrong.append((combo, generated, got, want))
    assert not wrong, f"{len(wrong)} of {len(TABLE) * 2} wrong, first {wrong[:4]}"
