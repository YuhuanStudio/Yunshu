"""Sampled (keyed) Qwen4 rows take prompt-copy windows, and the stream equals the one without them.

The keyed draw of a position depends on its logits, the seed and the generation index only, so a proposed token is kept
exactly when the row's own draw picks it: the proposal cannot move the distribution. The copier is made to propose what
the same seed produces without speculation (and, in the second case, something wrong at one depth).
"""

# ruff: noqa: F811  (imported fixtures are used as test arguments)

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.driver_layers import layer_for  # noqa: E402
from tests.support.round_driver_flashnext_dflash_support import dflash  # noqa: E402,F401
from tests.support.round_driver_flashnext_support import (  # noqa: E402
    CHUNK,
    PROMPTS,
    tiny,  # noqa: F401  (a fixture)
)
from yunshu_engine import batch_runner, copy_drafter  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

N = 12


def _run(lm, *, head=None, dflash_model=None):
    model = SimpleNamespace(language_model=lm)
    driver = RoundDriver(
        model,
        layer=layer_for(model),
        drafter=head,
        dflash_drafter=dflash_model,
        plain_verify=head is None and dflash_model is None,
        stop_tokens=set(),
        chunk=CHUNK,
        max_draft=1,
    )
    params = batch_runner.RowParams(0.9, 0.95, 0, 0.0, 11, 0.0)
    out = []
    driver.add(
        Request(
            PROMPTS[0],
            N,
            sampling=params,
            handle=0,
            draft=head is not None or dflash_model is not None,
        )
    )
    for _ in range(400):
        if not driver.busy():
            break
        out += [int(e.token) for e in driver.step() if e.token is not None]
    assert not driver.busy()
    return out, driver


def _oracle(truth, corrupt_at, proposed):
    def draft(self, max_draft=None):
        n = len(self.ctx) - len(PROMPTS[0])
        fut = list(truth[n : n + (max_draft or self.max_draft)]) if n >= 0 else []
        if len(fut) < 2:
            return []
        if corrupt_at is not None and len(fut) > corrupt_at:
            fut[corrupt_at] = (fut[corrupt_at] + 1) % 60
        proposed.append(len(fut))
        return fut

    return draft


@pytest.mark.parametrize("corrupt_at", [None, 1])
@pytest.mark.parametrize("drafted_by", ["head", "dflash"])
def test_a_sampled_row_copies_and_keeps_its_stream(
    tiny, dflash, monkeypatch, drafted_by, corrupt_at
):
    lm, head = tiny
    truth, _ = _run(lm)
    proposed: list[int] = []
    monkeypatch.setattr(
        copy_drafter.CopyDrafter, "draft", _oracle(truth, corrupt_at, proposed)
    )
    kwargs = {"head": head} if drafted_by == "head" else {"dflash_model": dflash}
    got, _driver = _run(lm, **kwargs)
    assert proposed, "the sampled row never took a copy run"
    assert got == truth
