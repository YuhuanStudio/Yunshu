"""Wrong drafts never change the output: spec on == spec off on the round driver.

A drafter may propose any tokens; the target verifies them. Here every draft is wrong (the target's own next
token, plus one, at every position), or the first draft is right and the rest are wrong. Emitted tokens must equal
the plain serial decode, and the counters must show the rejections.

Packed layer (tiny Qwen3.5 with an MTP head, Metal): the head's ``draft`` is replaced by a stub proposing wrong
tokens. Generic layer (tiny attention LM, CPU): a row drafter implementing the ``Drafter`` protocol proposes wrong
tokens through ``row_drafters``. A blind verifier (every draft accepted) is shown to fail the identity, so the
identity assertions are not vacuous.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_support import (  # noqa: F401,F811
    one_atom_prefill_segments,
    restore_probe_lane_mode,
)

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.round_driver_generic_support import (  # noqa: E402
    VOCAB,
    TinyLM,
    make,
    prompt,
    prompt_kwargs,
    reference,
    run,
    tokens,
)
from tests.support.round_driver_support import PROMPTS, N, _run, _tiny  # noqa: E402
from yunshu_engine.blocks.speculative import Accepted  # noqa: E402
from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.round_driver.ngram import NgramDrafter  # noqa: E402

PACKED_VOCAB = (
    500  # the packed tiny model's ids stay below this (test_round_driver's own wrap)
)


class Handle:
    def __init__(self):
        self.stats = SimpleNamespace(
            spec_drafted=0,
            spec_accepted=0,
            spec_rounds=0,
            spec_copy_rounds=0,
            spec_copy_tokens=0,
            spec_mode=None,
        )


# ── generic layer ────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


class ScriptedDrafter(NgramDrafter):
    """A ``Drafter`` that knows the greedy continuation and proposes wrong tokens: every draft is the target's
    token plus one, except (``right_first``) the first, which is the target's own token."""

    mode = "scripted"
    name = "scripted"

    def __init__(self, ids, ref, *, right_first=False):
        super().__init__("ngram")
        self.ids, self.ref, self.right_first = ids, ref, right_first

    def propose(self, context, room):
        pos = len(context) - len(
            self.ids
        )  # the emitted tokens so far: the next target token is ref[pos]
        out = []
        for k in range(max(room, 0)):
            t = self.ref[pos + k] if pos + k < len(self.ref) else 0
            out.append(t if (k == 0 and self.right_first) else (t + 1) % VOCAB)
        return out


class RowDrafters:
    """The driver's ``row_drafters`` factory: one fresh drafter per row."""

    def __init__(self, make_one):
        self.make_one = make_one

    def make(self):
        return self.make_one()


def _ngram_request(lm, ids, n, handle):
    return drv.Request(
        ids,
        n,
        handle=handle,
        prompt_kwargs=prompt_kwargs(lm, ids),
        draft=False,
        ngram=True,
    )


@pytest.mark.parametrize("right_first", [False, True])
def test_generic_wrong_drafts_emit_the_plain_tokens(cpu, right_first):
    lm = TinyLM()
    ids = prompt(12)
    ref = reference(lm, ids, N)
    h = Handle()
    d = make(
        lm,
        row_drafters=RowDrafters(
            lambda: ScriptedDrafter(ids, ref, right_first=right_first)
        ),
    )
    got = tokens(run(d, [_ngram_request(lm, ids, N, h)]), h)
    assert got == ref  # spec on == spec off
    st = h.stats
    assert st.spec_mode == "scripted" and st.spec_rounds > 0
    assert st.spec_drafted > st.spec_accepted
    if right_first:
        # the first draft lands in every window, the second never does
        assert st.spec_accepted == st.spec_rounds
    else:
        assert st.spec_accepted == 0


def test_generic_wrong_drafts_beside_other_rows(cpu):
    lm = TinyLM()
    prompts = [prompt(12, 1), prompt(9, 2)]
    refs = [reference(lm, p, N) for p in prompts]
    hs = [Handle(), Handle()]
    rows = [_ngram_request(lm, p, N, h) for p, h in zip(prompts, hs, strict=True)]
    drafters = iter(
        ScriptedDrafter(p, r, right_first=i == 1)
        for i, (p, r) in enumerate(zip(prompts, refs, strict=True))
    )
    d = make(lm, row_drafters=RowDrafters(lambda: next(drafters)))
    out = run(d, rows)
    for _p, r, h in zip(prompts, refs, hs, strict=True):
        assert tokens(out, h) == r
    assert hs[0].stats.spec_accepted == 0 and hs[1].stats.spec_accepted > 0


def test_generic_blind_verifier_is_caught_by_the_identity(cpu, monkeypatch):
    """Mutation: the verifier keeps every draft. The wrong tokens then reach the output, so the identity above
    would fail on this drafter."""

    def blind(
        pending, proposal, target, stops
    ):  # the driver passes the row's stop set (SPEC-45 L010)
        n = len(proposal.tokens)
        return Accepted(tuple(range(n + 1)), tuple(int(t) for t in target[: n + 1]))

    monkeypatch.setattr(drv, "accept", blind)
    lm = TinyLM()
    ids = prompt(12)
    ref = reference(lm, ids, N)
    h = Handle()
    d = make(lm, row_drafters=RowDrafters(lambda: ScriptedDrafter(ids, ref)))
    got = tokens(run(d, [_ngram_request(lm, ids, N, h)]), h)
    assert got != ref


# ── packed layer (Qwen3.5 tiny model, MTP head) ──────────────────────────────────────────────


@pytest.fixture(scope="module")
def tiny():
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    return _tiny()


def _wrong_head(ref_of, right_first=False):
    """The MTP head's ``draft(rows, heads, depths, first=None)``: wrong tokens at the row's next positions."""

    def draft(rows, heads, depths, first=None):
        out = []
        for row, depth in zip(rows, depths, strict=True):
            ref = ref_of[row.req.handle]
            g = row.generated
            got = []
            for k in range(depth):
                t = ref[g + k] if g + k < len(ref) else 0
                got.append(t if (k == 0 and right_first) else (t + 1) % PACKED_VOCAB)
            out.append(mx.array(got, dtype=mx.int32))
        return out

    return draft


def _packed(lm, drafter, prompts, draft, handles):
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    d = RoundDriver(lm, layer=layer_for(lm), drafter=drafter, stop_tokens=set())
    d.head.draft = draft
    out = {h: [] for h in handles}
    for p, h in zip(prompts, handles, strict=True):
        d.add(Request(p, N, handle=h))
    while d.busy():
        for e in d.step():
            out[e.handle].append(e.token)
    return [out[h] for h in handles], d


PACKED_CASES = [PROMPTS[0], PROMPTS[2]]


@pytest.mark.parametrize("right_first", [False, True])
def test_packed_wrong_drafts_emit_the_plain_tokens(tiny, right_first):
    lm, drafter = tiny
    refs = [_run(lm, None, [p])[0][0] for p in PACKED_CASES]
    handles = [Handle() for _ in PACKED_CASES]
    ref_of = dict(zip(handles, refs, strict=True))
    got, _ = _packed(
        lm, drafter, PACKED_CASES, _wrong_head(ref_of, right_first), handles
    )
    assert got == refs  # spec on == spec off
    for h in handles:
        st = h.stats
        assert st.spec_rounds > 0 and st.spec_drafted > st.spec_accepted
        if right_first:
            assert st.spec_accepted == st.spec_rounds
        else:
            assert st.spec_accepted == 0


def test_packed_blind_verifier_is_caught_by_the_identity(tiny, monkeypatch):
    """Mutation: the verifier keeps every draft. The output then differs from the plain decode."""

    def blind(
        pending, proposal, target, stops
    ):  # the driver passes the row's stop set (SPEC-45 L010)
        n = len(proposal.tokens)
        return Accepted(tuple(range(n + 1)), tuple(int(t) for t in target[: n + 1]))

    lm, drafter = tiny
    refs = [_run(lm, None, [p])[0][0] for p in PACKED_CASES]
    handles = [Handle() for _ in PACKED_CASES]
    ref_of = dict(zip(handles, refs, strict=True))
    monkeypatch.setattr(drv, "accept", blind)
    got, _ = _packed(lm, drafter, PACKED_CASES, _wrong_head(ref_of), handles)
    assert got != refs
