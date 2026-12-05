"""The shared prompt-copy block (blocks/copy_draft.py) and its round-driver hook for head-drafted rows.

The bookkeeping (``CopyRows``) is checked without MLX on fake rows; the tiny random Flash-Next model
(CPU) checks that a copied run is verified by the exact chain verify and the stream equals plain decode."""

# ruff: noqa: F811  (imported fixtures are used as test arguments)

from types import SimpleNamespace

import pytest

from yunshu_engine.blocks.copy_draft import HEAD_MIN_MATCH, CopyRows, setting_depth


def RowCopies(depth):  # noqa: N802  (the head's configuration of the block)
    return CopyRows(depth, min_match=HEAD_MIN_MATCH)


REPEAT = [
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
]


def fake_row(context, **over):
    row = SimpleNamespace(
        context=list(context),
        generated=0,
        drafting=True,
        force=False,
        keyed=None,
        generic=False,
        req=SimpleNamespace(
            max_tokens=100,
            guide=None,
            handle=SimpleNamespace(
                stats=SimpleNamespace(spec_copy_rounds=0, spec_copy_tokens=0)
            ),
        ),
    )
    for k, v in over.items():
        setattr(row, k, v)
    return row


def test_a_repeated_tail_proposes_the_continuation_and_a_landed_run_is_counted():
    copies = RowCopies(7)
    row = fake_row(REPEAT + [99, 98] + REPEAT[:14])  # the tail repeats REPEAT[:14]
    run = copies.propose(row)
    assert run == REPEAT[14:18], run  # a first copy offers the short width
    # the round commits 3 copied tokens and the target's own 4th
    row.context += run[:3] + [77]
    copies.propose(row)
    track = copies.rows[id(row)]
    assert (track.rounds, track.drafted, track.accepted) == (1, 4, 3)
    stats = row.req.handle.stats
    assert (stats.spec_copy_rounds, stats.spec_copy_tokens) == (1, 4)


def test_rejected_tokens_never_enter_the_index():
    copies = RowCopies(7)
    row = fake_row(REPEAT + [99, 98] + REPEAT[:14])
    run = copies.propose(row)
    row.context += [
        run[0],
        55,
    ]  # one copied token lands, the second is the target's own
    copies.propose(row)
    ctx = copies.rows[id(row)].copier.ctx
    assert ctx == row.context[: len(ctx)] and 55 in ctx
    assert run[1] not in ctx[-3:] or run[1] == 55


@pytest.mark.parametrize(
    "over",
    [dict(keyed=object()), dict(generic=True), dict(force=True), dict(drafting=False)],
)
def test_sampled_guided_forced_or_plain_rows_never_copy(over):
    copies = RowCopies(7)
    assert copies.propose(fake_row(REPEAT + [99] + REPEAT[:14], **over)) == []
    guided = fake_row(REPEAT + [99] + REPEAT[:14])
    guided.req.guide = object()
    assert copies.propose(guided) == []


def test_depth_zero_and_the_last_tokens_never_copy():
    row = fake_row(REPEAT + [99, 98] + REPEAT[:14])
    assert RowCopies(0).propose(row) == []
    near_end = fake_row(REPEAT + [99, 98] + REPEAT[:14])
    near_end.generated = (
        near_end.req.max_tokens - 2
    )  # room 1: one verify token, no draft
    assert RowCopies(7).propose(near_end) == []


def test_the_setting_caps_the_run_and_turns_copy_off(monkeypatch):
    from yunshu_engine import settings

    for rows, want in [(32, 7), (8, 7), (5, 4), (3, 2), (2, 0), (0, 0)]:
        monkeypatch.setattr(settings, "get", lambda name, rows=rows: rows)
        assert setting_depth(7) == want
    monkeypatch.setattr(settings, "get", lambda name: 32)
    assert setting_depth(15) == 15  # the layer's certified width caps the setting


def test_a_row_leaving_drops_its_state():
    copies = RowCopies(7)
    row = fake_row(REPEAT + [99, 98] + REPEAT[:14])
    copies.propose(row)
    copies.drop([row])
    assert not copies.rows


# ── tiny Flash-Next, CPU ─────────────────────────────────────────────────────────────────────────
pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from tests.support.round_driver_flashnext_support import (  # noqa: E402,F401
    PROMPTS,
    cpu,
    fresh_replay_store,
    run,
    tiny,
)


@pytest.mark.parametrize("lone", [True, False])
@pytest.mark.parametrize("corrupt_at", [None, 1])
def test_mtp_rows_verify_copy_runs_and_keep_the_plain_stream(
    tiny, monkeypatch, lone, corrupt_at
):
    """The copier is made to propose what plain decode produces next (a run wrong at one depth commits only the
    prefix before it); rows take windows wider than the head's depth, every copied token is judged by the verify,
    and the stream is the plain one, alone and beside another row."""
    from yunshu_engine import copy_drafter

    lm, head = tiny
    prompts = [PROMPTS[0], PROMPTS[1]]
    truths = {tuple(ids): run(lm, [ids], max_tokens=10)[0][0] for ids in prompts}
    proposed, judged = [], []

    def oracle(self, max_draft=None):
        for ids, truth in truths.items():
            if self.ctx[: len(ids)] == list(ids):
                n = len(self.ctx) - len(ids)
                fut = list(truth[n : n + (max_draft or self.max_draft)])
                if len(fut) < 2:
                    return []
                if corrupt_at is not None and len(fut) > corrupt_at:
                    fut[corrupt_at] = (fut[corrupt_at] + 1) % 60
                proposed.append(fut)
                return fut
        return []

    monkeypatch.setattr(copy_drafter.CopyDrafter, "draft", oracle)
    real = copy_drafter.CopyDrafter.observe_copy

    def observe(self, n, accepted, *a, **k):
        judged.append((n, accepted))
        return real(self, n, accepted, *a, **k)

    monkeypatch.setattr(copy_drafter.CopyDrafter, "observe_copy", observe)
    from yunshu_engine.round_driver.driver import RoundDriver

    seen = []
    real_draft = RoundDriver._draft

    def draft(self, rows, heads, first=None, sync=False):
        real_draft(self, rows, heads, first, sync)
        seen.append(self.copied_rows)
        # widened in place
        assert all(rows[b].nd > 0 and rows[b].copy_run for b in self.copied_rows)

    monkeypatch.setattr(RoundDriver, "_draft", draft)
    use = prompts[:1] if lone else prompts
    got, driver = run(lm, [list(p) for p in use], head=head)
    for i, ids in enumerate(use):
        assert got[i] == truths[tuple(ids)]
    assert proposed and judged, "no copy round was taken"
    assert (
        max(len(p) for p in proposed) > driver.max_draft
    )  # wider than the head's own window
    if corrupt_at is None:
        assert any(n == a for n, a in judged), "a faithful copy never landed whole"
    else:
        assert all(
            a <= corrupt_at for n, a in judged if n > corrupt_at
        )  # nothing past the wrong token landed
    assert driver.drafted > 0
    assert any(seen), "the driver's head draft never took a copy run"


def test_the_cap_bounds_the_run_and_engagement_counts_the_first_run_once():
    from yunshu_engine import engagement

    engagement.reset()
    copies = RowCopies(7)
    plain = fake_row(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    )  # nothing repeats
    assert copies.propose(plain, 7) == []
    assert (
        "copy_rounds" not in engagement.snapshot()
    )  # a row that never copied is not an engaged copy row
    row = fake_row(REPEAT + [99, 98] + REPEAT[:14])
    assert (
        len(copies.propose(row, 2)) <= 2
        and engagement.snapshot()["copy_rounds"]["count"] == 1
    )
    copies.propose(row, 1)  # a cap below two tokens: no copy window
    assert copies.rows[id(row)].proposed == []


def test_a_row_dropped_after_its_last_round_settles_that_round():
    copies = RowCopies(7)
    row = fake_row(REPEAT + [99, 98] + REPEAT[:14])
    run = copies.propose(row)
    row.context += run[:2] + [77]
    track = copies.rows[id(row)]
    copies.drop([row])
    assert (track.rounds, track.drafted, track.accepted) == (1, len(run), 2)
