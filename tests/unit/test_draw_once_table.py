"""Every bias, ban, penalty and mask is applied exactly once, on every token-selection path (R3-FORWARD F1).

The distribution a row draws from (what its sampler is handed, what it reports) is compared with a reference that applies
each processor once; a greedy fast path, which hands out no distribution, is compared by token on logits where applying a
bias or penalty a second time changes the winner. Rows carry the flags ``RoundDriver.add`` sets.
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
from yunshu_engine.blocks.head import draw_logits, row_logprobs  # noqa: E402
from yunshu_engine.round_driver import contracts  # noqa: E402
from yunshu_engine.round_driver.driver import (  # noqa: E402
    RoundDriver,
    _Row,
    draft_penalty,
    generic_processors,
)
from yunshu_engine.tool_call_grammar import apply_bitmask  # noqa: E402

SUPPRESSED, EOS, BIASED, TOP, MASKED = 3, 2, 9, 40, 50
GEN = [30, 31, 32]
# presence, frequency, repetition, logit_bias, suppress, ignore_eos, min_tokens / top-n-sigma
TABLE = list(
    itertools.product(
        [0.0, 1.5],
        [0.0, 0.5],
        [1.0, 1.3],
        [None, {BIASED: 6.0}],
        [False, True],
        [False, True],
        [None, "min", "sigma"],
    )
)
# (path, sampling): the rows ``add`` can build
ROWS = [
    ("nodraft", "greedy"),
    ("nodraft", "sampled"),
    ("nodraft", "mirostat"),
    ("nodraft", "xtc"),
    ("keyed", "sampled"),
    ("mtp", "greedy"),
    ("mtp", "sampled"),
    ("ngram", "greedy"),
    ("dflash", "greedy"),
    ("dflash", "sampled"),
]


def _processors(pres, freq, rep, bias, suppress, ignore_eos, mask):
    procs = vbr.build_penalty_processors(rep, freq, pres, bias)
    if suppress or ignore_eos or mask:
        procs = [
            *procs,
            vbr.TokenMaskProcessor(
                suppress=[SUPPRESSED] if suppress else None,
                eos_ids=[EOS],
                ignore_eos=ignore_eos,
                min_tokens=6 if mask == "min" else 0,
                top_n_sigma=1.5 if mask == "sigma" else 0.0,
            ),
        ]
    return procs


class _Guide:
    """Forbids one token at every position."""

    words = (V + 31) // 32
    constrained = True
    fault = None

    def _bits(self):
        bits = np.ones(self.words * 32, dtype=np.uint8)
        bits[MASKED] = 0
        return np.packbits(bits, bitorder="little").view(np.int32)

    def mask(self):
        return self._bits()

    def plan(self, drafts, n):
        return np.stack([self._bits()] * n)


def _params(sampling):
    if sampling == "greedy":
        return None
    extra = {
        "mirostat": {"mirostat": 2},
        "xtc": {"xtc_probability": 0.5, "xtc_threshold": 0.1},
    }.get(sampling, {})
    return vbr.RowParams(temperature=0.8, top_p=1.0, top_k=0, min_p=0.0, **extra)


class _Seen:
    """A keyed sampler that keeps the distribution it was handed."""

    def __init__(self, sampler, seen):
        self.sampler, self.seen = sampler, seen
        self.params = sampler.params

    def sample_positions(self, lp, positions):
        self.seen.append(lp)
        return self.sampler.sample_positions(lp, positions)


def _fresh(combo, generated):
    """Processors with the counts of the draws made so far."""
    procs = _processors(*combo)
    for p in procs:
        if hasattr(p, "window_row"):
            p._counts(V)
            p.commit_tokens(GEN[:generated][:-1])
    return procs


def _logits():
    mx.random.seed(5)
    lg = mx.random.normal((1, V))
    # a second bias (+6) or presence penalty (-1.5) changes the winner among these
    lg[0, TOP] = 10.0
    lg[0, GEN[0]] = 12.0
    lg[0, BIASED] = 3.0
    lg[0, SUPPRESSED] = 40.0
    lg[0, EOS] = 39.0
    lg[0, MASKED] = 45.0
    return lg


def _case(path, sampling, logprobs, guided, combo, generated):
    """``(problem or None)`` of one row's draw."""
    procs = _processors(*combo)
    params = _params(sampling)
    drafting = path in ("mtp", "dflash")
    keyed = None
    if sampling == "sampled" and path != "nodraft":
        keyed = ks.KeyedSampler(params, 99)
    fast = drafting or keyed is not None or path == "ngram"
    penalty = draft_penalty(procs) if fast else None
    generic = False
    if fast and generic_processors(procs, guided, logprobs):
        generic = True
        penalty = next((p for p in procs if hasattr(p, "window_row")), None)
    gen = GEN[:generated]
    seen: list = []
    row = _Row(
        req=SimpleNamespace(
            guide=_Guide() if guided else None,
            processors=procs,
            logprobs=logprobs,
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
        keyed=None if keyed is None else _Seen(keyed, seen),
        base=ks.seed_base(99) if sampling == "sampled" else None,
    )
    for p in procs:  # what earlier draws counted
        if hasattr(p, "window_row"):
            p._counts(V)
            p.commit_tokens(gen[:-1])
    lg = _logits()
    want = lg
    if guided:
        want = apply_bitmask(want, _Guide().mask())
    want = contracts.window_processed(
        _fresh(combo, generated),
        want,
        list(PROMPT) + gen,
        generated,
        [gen[-1]] if gen else None,
    )
    ref = row_logprobs(draw_logits(want) if sampling == "sampled" else want)

    driver = object.__new__(RoundDriver)
    driver.dflash = None
    driver.lm = None

    def sample(row, lp, ahead=0):
        seen.append(lp)
        return mx.argmax(lp, axis=-1)

    driver._sample = sample
    report = None
    if path == "dflash":
        if row.generic:
            drawn = contracts.window_processed(
                procs, lg, row.context, row.generated, [row.pending], [-1]
            )
            pen = None
        else:
            drawn = contracts.static_rows(procs, row.penalty, row.generated, lg)
            pen = row.penalty
        tok, probs = ks.tree_target_rows(
            drawn[None],
            TreeShape([-1]),
            row.generated,
            row.keyed,
            SimpleNamespace(logprobs=logprobs),
            pen,
            mx.array([row.pending], dtype=mx.int32),
        )
        if row.keyed is None:
            seen.append(probs.reshape(1, V))
    else:
        kind = "d" if generated else "p"
        item = contracts.Item(kind, row, None, len(PROMPT) - 1, len(PROMPT), 0, 1)
        ((_, tok, report),) = driver._draw([item], None, target_logits=lg)
    got = int(tok.reshape(-1)[0].item())
    if seen:
        lp = np.array(seen[-1].reshape(-1).astype(mx.float32))
        exp = np.array(ref.reshape(-1).astype(mx.float32))
        if not np.allclose(lp, exp, atol=1e-4):
            worst = int(np.nanargmax(np.abs(np.nan_to_num(lp - exp, posinf=1e9))))
            return f"distribution differs at token {worst}: {lp[worst]} != {exp[worst]}"
    if keyed is not None:
        expected = int(keyed.sample_positions(ref, [generated]).item())
    else:
        expected = int(mx.argmax(ref, axis=-1).item())
    if got != expected:
        return f"token {got} != {expected}"
    if report is not None:
        said = float(report[0].item())
        reported_ref = ref
        if abs(said - float(reported_ref[0, got].item())) > 1e-4:
            return f"reported logprob {said} != {float(reported_ref[0, got].item())}"
    return None


@pytest.mark.parametrize("logprobs", [False, True], ids=["silent", "logprobs"])
@pytest.mark.parametrize(
    "path, sampling, guided",
    [
        (path, sampling, guided)
        for path, sampling in ROWS
        for guided in (False, True)
        if path != "dflash" or not guided
    ],
)
def test_every_processor_is_applied_once(path, sampling, guided, logprobs):
    wrong = []
    for combo, generated in itertools.product(TABLE, (0, 3)):
        if path == "dflash" and generated == 0:
            continue  # a row's first token is drawn by ``_draw``
        problem = _case(path, sampling, logprobs, guided, combo, generated)
        if problem:
            wrong.append((combo, generated, problem))
    assert not wrong, f"{len(wrong)} wrong, first {wrong[:3]}"
