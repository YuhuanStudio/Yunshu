"""The family-free tail of a speculative round: emit the accepted path, count the round, feed the copy drafter and
the spec metrics. Qwen3.5 DFlash, Flash-Next DFlash (and any later chain / tree verifier) call these after their own
verify, so the accept / commit bookkeeping exists once (MS-182)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from yunshu_engine.blocks.head import top_logprobs_device
from yunshu_engine.round_driver.contracts import PerRow

if TYPE_CHECKING:
    from yunshu_engine.round_driver.contracts import Event


def emit_path(
    driver, r, path, committed, extra, lp, events: list[Event], *, stop_plain
) -> int:
    """Emit the accepted tokens of row ``r`` one by one (per-position extras and logprobs); stops at a finish, a
    forced token, or a masked single-token round (``stop_plain``). Returns the tokens used."""
    used = 0
    for p, token in zip(path, committed, strict=True):
        emit_extra = extra[p] if isinstance(extra, PerRow) else extra
        if r.req.logprobs and lp is not None:
            emit_extra = [lp[p, token]]
            if r.req.top_logprobs:
                emit_extra += list(
                    top_logprobs_device(lp[p : p + 1], r.req.top_logprobs)
                )
        used += driver._emit(r, [int(token)], emit_extra, events)
        if r.finished or r.force or stop_plain:
            break
    return used


def count_round(stats: dict, r, drafted: int, used: int, copied: bool) -> None:
    """Per-row round counters (rounds, nodes, used, copy rounds, accepted-length histogram)."""
    st = stats.setdefault(
        id(r), dict(rounds=0, nodes=0, used=0, copy=0, copy_used=0, hist=[0] * 17)
    )
    st["rounds"] += 1
    st["hist"][min(16, max(0, used - 1))] += 1
    st["nodes"] += drafted
    st["used"] += used
    if copied:
        st["copy"] += 1
        st["copy_used"] += used


def count_copy_round(handle, committed: int) -> None:
    """The one place a prompt-copy verify round is added to the request's stats (``spec_copy_rounds`` /
    ``spec_copy_tokens``, reported as ``x_yunshu.speculative.copy``): every family and drafter calls this,
    once per copy round, with the tokens the round committed."""
    st = getattr(handle, "stats", None)
    if st is not None:
        st.spec_copy_rounds += 1
        st.spec_copy_tokens += committed


def feed_copier(
    copiers: dict, r, committed, used: int, drafted: int, copied: bool
) -> None:
    copier = copiers.get(id(r))
    if copier is None:
        return
    copier.extend(committed[:used])
    if copied and drafted:
        count_copy_round(r.req.handle, used)
        copier.observe_copy(drafted, max(0, used - 1))
    else:
        copier.observe_model(used)


def observe_round(driver, r, drafted: int, used: int) -> None:
    """Driver totals and the request's spec metrics for a round that drafted ``drafted`` tokens."""
    if not drafted:
        return
    driver.drafted += drafted
    driver.accepted += max(0, used - 1)
    st = getattr(r.req.handle, "stats", None)
    if st is not None:
        from yunshu_engine.spec_metrics import observe

        st.spec_drafted += drafted
        st.spec_accepted += max(0, used - 1)
        st.spec_rounds += 1
        observe(st, max(0, used - 1), drafted)
