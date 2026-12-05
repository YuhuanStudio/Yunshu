"""Prompt-copy windows on packed Qwen3.5 MTP rows (needs M5-class tensor ops, like the other packed-layer tests).

The shared block (blocks/copy_draft.py) and the driver hook are the ones Flash-Next MTP rows use
(tests/unit/test_copy_draft_block.py); here the head is the Qwen3.5 MTP head and the decode set the packed one, whose
window is at most MAX_WINDOW tokens. The copier is made to propose what plain decode produces next."""

# ruff: noqa: F811  (imported fixtures are used as test arguments)

import pytest

from tests.support.round_driver_support import PROMPTS, N, _run, tiny  # noqa: F401


@pytest.mark.parametrize("corrupt_at", [None, 1])
def test_qwen35_mtp_rows_verify_copy_runs_and_keep_the_plain_stream(
    tiny, monkeypatch, corrupt_at
):
    from yunshu_engine import copy_drafter
    from yunshu_engine.round_driver.batch import MAX_WINDOW
    from yunshu_engine.round_driver.driver import RoundDriver

    lm, drafter = tiny
    ref = [_run(lm, None, [p])[0][0] for p in PROMPTS]
    truths = {tuple(p): r for p, r in zip(PROMPTS, ref, strict=True)}
    proposed, judged = [], []

    def oracle(self, max_draft=None):
        for ids, truth in truths.items():
            if self.ctx[: len(ids)] == list(ids):
                n = len(self.ctx) - len(ids)
                fut = list(truth[n : n + (max_draft or self.max_draft)])
                if len(fut) < 2:
                    return []
                if corrupt_at is not None and len(fut) > corrupt_at:
                    fut[corrupt_at] = (fut[corrupt_at] + 1) % 500
                proposed.append(fut)
                return fut
        return []

    monkeypatch.setattr(copy_drafter.CopyDrafter, "draft", oracle)
    real = copy_drafter.CopyDrafter.observe_copy

    def observe(self, n, accepted, *a, **k):
        judged.append((n, accepted))
        return real(self, n, accepted, *a, **k)

    monkeypatch.setattr(copy_drafter.CopyDrafter, "observe_copy", observe)
    taken = []
    real_draft = RoundDriver._draft

    def draft(self, rows, heads, first=None, sync=False):
        real_draft(self, rows, heads, first, sync)
        taken.append(self.copied_rows)

    monkeypatch.setattr(RoundDriver, "_draft", draft)
    got, driver = _run(lm, drafter, PROMPTS)
    assert got == ref  # solo == concurrent == spec off, with copy windows in the rounds
    assert proposed and judged and any(taken), "no copy round was taken"
    # the packed decode set's window
    assert max(len(p) for p in proposed) <= MAX_WINDOW - 1
    if corrupt_at is None:
        assert any(n == a for n, a in judged), "a faithful copy never landed whole"
    else:
        assert all(a <= corrupt_at for n, a in judged if n > corrupt_at)
