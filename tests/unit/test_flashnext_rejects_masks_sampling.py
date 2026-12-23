"""Flash-Next rows (the layer Qwen4 is served on): a rejected draft, a grammar mask and a sampled draw together change no token.

Each request is decoded token by token, alone; then with drafts, three rows in one batch, where every draft is right, every draft is wrong, or
the two alternate (so rows of one step keep different lengths). The head drafts one token; windows of 3 to 8, as copy and DFlash chains have them, are scripted
on all three backends. The quality gate scores logits after rejected drafts on the real
checkpoint; it asks greedy requests without a grammar, so the draw itself is held here (B-042)."""
# ruff: noqa: F811

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for
from tests.support.mask_guide import MaskGuide
from tests.support.round_driver_flashnext_dflash_support import make_dflash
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


def _run(lm, handles, *, head=None, dflash=None, masked=False, sampled=False, tokens=N):
    driver = rd.RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        drafter=head,
        dflash_drafter=dflash,
        plain_verify=head is None and dflash is None,
        stop_tokens=set(),
        chunk=CHUNK,
        max_draft=1,
    )
    for i in handles:
        driver.add(
            rd.Request(
                PROMPTS[i],
                tokens,
                handle=i,
                draft=head is not None or dflash is not None,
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


def _windows(monkeypatch, truth, seen, width_of=None):
    """Every step is a window of 3 to 8 positions over the serial run's tokens with one wrong token; its place goes round and differs between the rows."""
    turn = {}

    def window(self, row, width):
        if row.req.sampling is not None and row.keyed is None:
            return []  # as the driver itself: such a row draws in serial order only
        tokens, i = truth[row.req.handle], row.req.handle
        turn[i] = t = turn.get(i, i) + 1
        if width_of is not None:
            width_of[i] = 1
        draft = list(tokens[row.generated : row.generated + 2 + t % 6])
        draft = draft[: len(tokens) - row.generated - 1]
        if len(draft) < 2:
            return []
        at = (t // 2) % len(draft)
        draft[at] = draft[at] - 1 if draft[at] else 1
        seen.append((len(draft) + 1, at + 1))
        if width_of is not None:
            width_of[i] = len(draft) + 1
        return draft

    monkeypatch.setattr(rd.RoundDriver, "_forced_window", window)
    monkeypatch.setattr(rd.RoundDriver, "_pipeline_ok", lambda self: False)


@pytest.mark.parametrize("backend", ["plain", "mtp", "dflash"])
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_windows_of_three_to_eight_that_lose_a_part_emit_the_serial_tokens(
    tiny, monkeypatch, masked, sampled, backend
):
    """The widths a copy or DFlash chain has, on each of the layer's three drafting backends."""
    lm, head = tiny
    kw = dict(masked=masked, sampled=sampled, tokens=48)
    serial = _serial(lm, **kw)
    draft, restore = make_dflash(lm) if backend == "dflash" else (None, lambda: None)
    try:
        seen = []
        _windows(monkeypatch, serial, seen)
        got, _ = _run(
            lm,
            range(len(PROMPTS)),
            head=head if backend == "mtp" else None,
            dflash=draft,
            **kw,
        )
    finally:
        restore()
    assert got == serial
    if sampled and backend == "plain":
        assert not seen  # a driver without a drafter has no keyed draws, so no windows
        return
    assert {w for w, _ in seen} == set(range(3, 9))
    assert all(kept < w for w, kept in seen) and len({k for _, k in seen}) > 3


def test_the_mask_and_the_sampler_change_the_reply(tiny):
    """Or the cells above would all test the greedy one."""
    lm, _ = tiny
    plain = _serial(lm)
    assert _serial(lm, masked=True) != plain and _serial(lm, sampled=True) != plain


def test_state_of_a_rejected_draft_that_is_kept_is_caught(tiny, monkeypatch):
    """A rollback that keeps one rejected position too many: the tokens differ, so the identities above are not vacuous."""
    lm, _ = tiny
    serial = _serial(lm, tokens=48)
    kept_too_much, width_of = [], {}
    _windows(monkeypatch, serial, [], width_of)
    original = rd.commit_rows

    def commit(batch, used):
        # in every window of this test the rows behind ``used`` were rejected, so there is always one to keep
        room = [width_of[r.req.handle] > 1 for r in batch.rows]
        kept_too_much.append(any(room))
        return original(batch, [u + r for u, r in zip(used, room, strict=True)])

    monkeypatch.setattr(rd, "commit_rows", commit)
    got, _ = _run(lm, range(len(PROMPTS)), tokens=48)
    assert any(kept_too_much)
    assert got != serial
