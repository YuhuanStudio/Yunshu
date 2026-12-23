"""Flash-Next rows (the layer Qwen4 is served on): a rejected draft, a grammar mask and a sampled draw together change no token.

Each request is decoded token by token, alone; then with drafts, three rows in one batch, where every draft is right, every draft is wrong, or
the two alternate (so rows of one step keep different lengths). The quality gate scores logits after rejected drafts on the real
checkpoint; it asks greedy requests without a grammar, so the draw itself is held here (B-042)."""
# ruff: noqa: F811

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for
from tests.support.mask_guide import MaskGuide
from tests.support.round_driver_flashnext_support import (  # noqa: F401
    CHUNK,
    PROMPTS,
    cpu,
    fresh_replay_store,
    mx,
    tiny,
)

pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.batch_runner import RowParams  # noqa: E402
from yunshu_engine.round_driver import driver as rd  # noqa: E402

N = 14
VOCAB = 64  # tiny_config


def _run(lm, handles, *, head=None, masked=False, sampled=False):
    driver = rd.RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        drafter=head,
        plain_verify=head is None,
        stop_tokens=set(),
        chunk=CHUNK,
        max_draft=1,
    )
    for i in handles:
        driver.add(
            rd.Request(
                PROMPTS[i],
                N,
                handle=i,
                draft=head is not None,
                sampling=RowParams(0.8, 0.95, 0, 0.0, 21 + i, 0.0) if sampled else None,
                guide=MaskGuide(VOCAB) if masked else None,
            )
        )
    out = {i: [] for i in handles}
    for _ in range(400):
        if not driver.busy():
            break
        for e in driver.step():
            if e.token is not None:
                out[e.handle].append(int(e.token))
    assert not driver.busy()
    return out, driver


def _drafts(monkeypatch, truth, wrong):
    """The head proposes the serial run's next token, or another one where ``wrong(row, step)`` says so."""
    original = flashnext.FlashNextHead.draft

    def draft(self, rows, heads, depths, first=None):
        out = original(self, rows, heads, depths, first)
        for b, (row, depth) in enumerate(zip(rows, depths, strict=True)):
            tokens = truth[row.req.handle]
            if depth and row.generated < len(tokens):
                t = tokens[row.generated]
                if wrong(row.req.handle, row.generated):
                    t = t - 1 if t else 1
                out[b] = mx.array([t], dtype=mx.int32)
        return out

    monkeypatch.setattr(flashnext.FlashNextHead, "draft", draft)


WRONG = {
    "right": lambda row, at: False,
    "wrong": lambda row, at: True,
    "mixed": lambda row, at: (row + at) % 2 == 0,
}


def _serial(lm, **kw):
    out = {}
    for i in range(len(PROMPTS)):
        out.update(_run(lm, [i], **kw)[0])
    return out


@pytest.mark.parametrize("drafts", sorted(WRONG))
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_drafted_rows_emit_the_serial_tokens(
    tiny, monkeypatch, masked, sampled, drafts
):
    lm, head = tiny
    serial = _serial(lm, masked=masked, sampled=sampled)
    _drafts(monkeypatch, serial, WRONG[drafts])
    got, driver = _run(
        lm, range(len(PROMPTS)), head=head, masked=masked, sampled=sampled
    )
    assert driver.drafted > 0
    if drafts == "right":
        assert driver.accepted > 0
    elif drafts == "wrong":
        assert driver.accepted == 0
    else:
        assert 0 < driver.accepted < driver.drafted
    assert got == serial


def test_the_mask_and_the_sampler_change_the_reply(tiny):
    """Or the cells above would all test the greedy one."""
    lm, _ = tiny
    plain = _serial(lm)
    assert _serial(lm, masked=True) != plain and _serial(lm, sampled=True) != plain


def test_state_of_a_rejected_draft_that_is_kept_is_caught(tiny, monkeypatch):
    """A rollback that keeps the whole window: the tokens differ, so the identity above is not vacuous."""
    lm, head = tiny
    serial = _serial(lm)
    _drafts(monkeypatch, serial, WRONG["wrong"])
    original = rd.commit_rows
    monkeypatch.setattr(
        rd,
        "commit_rows",
        lambda batch, used: original(batch, [2 if u else u for u in used]),
    )
    try:
        got, _ = _run(lm, range(len(PROMPTS)), head=head)
    except Exception:  # noqa: BLE001  the batch itself refuses a position that is not there
        return
    assert got != serial
