"""DFlash2 on Flash-Next driver rows (tiny random Flash-Next + tiny DFlash2, CPU)."""

# ruff: noqa: F811  (imported fixtures are used as test arguments)

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_flashnext_dflash_support import dflash, mx  # noqa: F401,F811

pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from tests.support.round_driver_flashnext_support import (  # noqa: E402,F401
    CHUNK,
    PROMPTS,
    _media_request,
    cpu,
    fresh_replay_store,
    run,
    run_requests,
    tiny,
)
from yunshu_engine.arch.qwen4 import flashnext_dflash as fd  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402


def run_dflash(model, draft, ids_list, *, join_after=None, max_tokens=10):
    driver = RoundDriver(
        SimpleNamespace(language_model=model),
        layer=layer_for(SimpleNamespace(language_model=model)),
        dflash_drafter=draft,
        stop_tokens=set(),
        chunk=CHUNK,
    )
    out = {i: [] for i in range(len(ids_list))}
    pending = list(enumerate(ids_list))
    steps = 0
    while pending or driver.busy():
        while pending and (join_after is None or steps >= join_after[pending[0][0]]):
            i, ids = pending.pop(0)
            driver.add(Request(ids, max_tokens, handle=i))
        for event in driver.step():
            if event.token is not None:
                out[event.handle].append(int(event.token))
        steps += 1
        assert steps < 400
    return out, driver


def test_dflash_flash_next_driver_wiring(tiny, dflash):
    from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash

    lm, _ = tiny
    driver = RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        dflash_drafter=dflash,
        chunk=CHUNK,
    )
    assert isinstance(driver.dflash, FlashNextDFlash) and driver.batch is driver.dflash
    assert driver.head is None and driver.can_draft
    assert driver.dflash.capture_ids == [0, 1]


def test_dflash_solo_equals_plain_and_concurrent(tiny, dflash):
    lm, _ = tiny
    plain = [run(lm, [ids])[0][0] for ids in PROMPTS]
    solo = [run_dflash(lm, dflash, [ids])[0][0] for ids in PROMPTS]
    assert solo == plain
    together, driver = run_dflash(lm, dflash, PROMPTS)
    assert [together[i] for i in range(len(PROMPTS))] == plain
    assert driver.drafted > 0
    late, _ = run_dflash(lm, dflash, PROMPTS, join_after=[0, 4, 9])
    assert [late[i] for i in range(len(PROMPTS))] == plain


@pytest.mark.parametrize("corrupt_at", [None, 2])
@pytest.mark.parametrize("lone", [True, False])
def test_dflash_oracle_chains_commit_whole_windows(
    tiny, dflash, monkeypatch, corrupt_at, lone
):
    """Chains that are what plain decode produces next commit all their positions (QSA indexer, PLE history
    and GDN state advance by the whole window); a chain wrong at one depth commits the prefix and rolls the
    rest back. The stream is the plain one either way, with the next round drafted before the verify is read
    back (a lone row) or after (two rows)."""
    from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash

    lm, _ = tiny
    for ids in PROMPTS:
        truth = run(lm, [ids], max_tokens=10)[0][0]

        def oracle(self, dh, anchor, row, truth=truth, generated=None):
            n = row.generated if generated is None else generated
            future = (truth[n : n + 15] + [0] * 15)[:15]
            if corrupt_at is not None:
                future[corrupt_at] = (future[corrupt_at] + 1) % 60
            return mx.array(future, dtype=mx.int32)

        monkeypatch.setattr(FlashNextDFlash, "_chain", oracle)
        got, _ = run_dflash(lm, dflash, [ids] if lone else [ids, PROMPTS[1]])
        assert got[0] == truth, (corrupt_at, lone)


def test_media_rows_on_dflash_keep_their_stream_beside_text_rows(tiny, dflash):
    lm, _ = tiny
    plain = run_requests(lm, [_media_request(lm, PROMPTS[2], shift=5, handle=3)])[0][3]
    got, driver = run_requests(
        lm,
        [
            _media_request(lm, PROMPTS[2], shift=5, handle=3),
            Request(PROMPTS[1], 10, handle=4),
        ],
        dflash=dflash,
    )
    assert got[3] == plain
    assert got[4] == run(lm, [PROMPTS[1]])[0][0]


def test_dflash_chain_depth_follows_the_cost_aware_budget(tiny, dflash):
    from yunshu_engine.arch.qwen4.flashnext_dflash import CHAIN_DEPTH

    lm, _ = tiny
    driver = RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        dflash_drafter=dflash,
        chunk=CHUNK,
    )
    batch = driver.dflash
    row = SimpleNamespace()
    budget = batch._budget(row)
    assert budget.size == min(
        CHAIN_DEPTH, batch.positions
    )  # the old lane's cap of seven drafts
    assert batch._budget(row) is budget
    assert batch.positions == dflash.config.block_size - 1


def test_tail_replay_on_dflash_rows(tiny, dflash):
    from yunshu_engine.round_driver import replay

    lm, _ = tiny
    ids = PROMPTS[0]

    def go():
        driver = RoundDriver(
            SimpleNamespace(language_model=lm),
            layer=layer_for(SimpleNamespace(language_model=lm)),
            dflash_drafter=dflash,
            stop_tokens=set(),
            chunk=CHUNK,
        )
        driver.idle_budget = CHUNK
        out = []
        driver.add(Request(ids, 10, handle=0))
        for _ in range(200):
            if not driver.busy():
                break
            out += [int(e.token) for e in driver.step() if e.token is not None]
        return out

    first = go()
    assert replay.stats()["stored"] >= 1
    assert go() == first
    assert replay.stats()["replayed"] >= 1


@pytest.mark.parametrize("lone", [True, False])
@pytest.mark.parametrize("corrupt_at", [None, 1])
def test_flash_dflash_rows_verify_copy_chains_and_keep_the_plain_stream(
    tiny, dflash, monkeypatch, lone, corrupt_at
):
    """Copy rounds on Flash-Next DFlash rows (O23-7): a row whose context repeats proposes a copy chain, the exact chain verify checks it,
    and the stream equals the plain one. The copier is made to propose what plain decode produces next (a chain wrong at one depth commits the
    prefix); a round that took the copy chain is counted in the row's stats."""
    from yunshu_engine import copy_drafter

    lm, _ = tiny
    prompts = [PROMPTS[0], PROMPTS[1]]
    truths = {tuple(ids): run(lm, [ids], max_tokens=10)[0][0] for ids in prompts}
    proposed = []

    def oracle(self, max_draft=None):
        for ids, truth in truths.items():
            if self.ctx[: len(ids)] == list(ids):
                n = len(self.ctx) - len(ids)
                fut = list(truth[n : n + (max_draft or self.max_draft)])
                if len(fut) < 2:
                    return []
                if corrupt_at is not None and len(fut) > corrupt_at:
                    fut[corrupt_at] = (fut[corrupt_at] + 1) % 60
                proposed.append(len(fut))
                return fut
        return []

    monkeypatch.setattr(copy_drafter.CopyDrafter, "draft", oracle)
    judged = []
    monkeypatch.setattr(
        copy_drafter.CopyDrafter,
        "observe_copy",
        lambda self, n, accepted, *a, **k: judged.append((n, accepted)),
    )
    got, driver = run_dflash(lm, dflash, [prompts[0]] if lone else prompts)
    for i, ids in enumerate(prompts[: 1 if lone else 2]):
        assert got[i] == truths[tuple(ids)]
    assert proposed and judged, "no copy round was taken"
    assert any(n > 0 for n, _ in judged)
    assert driver.drafted > 0


def test_a_sampled_or_guided_row_never_takes_a_copy_chain():
    from types import SimpleNamespace as NS

    from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash

    ok = NS(keyed=None, req=NS(guide=None), generic=False)
    assert FlashNextDFlash._copyable(ok)
    assert not FlashNextDFlash._copyable(
        NS(keyed=object(), req=NS(guide=None), generic=False)
    )
    assert not FlashNextDFlash._copyable(
        NS(keyed=None, req=NS(guide=object()), generic=False)
    )
    assert not FlashNextDFlash._copyable(
        NS(keyed=None, req=NS(guide=None), generic=True)
    )


def pin_mode(monkeypatch, plain_of, width=2):
    """Pin each step's mode: ``plain_of(steps)``, ``steps`` the plain steps plus lane rounds run so far (it does not move while the driver
    settles a queued plain step, so a mode asked for stands until it has run), and the draft width of a lane round. The measured-rate
    choice (``_plain_mode``) and the budget's width are replaced."""
    from yunshu_engine.spec_schedule import NodeBudget

    lane_rounds = {"n": 0}
    real_step = fd.FlashNextDFlash.step

    def step(self, driver):
        out = real_step(self, driver)
        lane_rounds["n"] += 1
        return out

    monkeypatch.setattr(fd.FlashNextDFlash, "step", step)
    monkeypatch.setattr(
        fd.FlashNextDFlash,
        "_plain_mode",
        lambda self: plain_of(lane_rounds["n"] + self.plain_steps),
    )
    monkeypatch.setattr(NodeBudget, "choose", lambda self, room, ctx=None: width)


def test_every_flash_next_dflash_round_reaches_the_gpu_window_and_the_stage_profile(
    tiny, dflash, monkeypatch
):
    """The round_profile suite reads the GPU window timeline and the stage census from the decode rounds; the Flash-Next DFlash batch overrode
    ``_step_rows`` without the hooks the Qwen3.5 batch has, so its profile runs found no evidence."""
    from yunshu_engine import gpu_window
    from yunshu_engine.round_driver.stage_profile import RoundProfile

    ticks, begins, marks = [], [], []
    monkeypatch.setattr(gpu_window, "tick", lambda **kw: ticks.append(1))
    monkeypatch.setattr(gpu_window, "mark", marks.append)
    real_begin = RoundProfile.begin
    monkeypatch.setattr(
        RoundProfile, "begin", lambda self: begins.append(1) or real_begin(self)
    )
    # every round is a lane round here (a plain round runs on the driver's own path and reaches the plain hooks instead)
    pin_mode(monkeypatch, lambda steps: False)
    lm, _ = tiny
    _, driver = run_dflash(lm, dflash, [PROMPTS[0]], max_tokens=12)
    assert driver.steps > 0 and len(ticks) >= 5 and len(begins) >= 5
    # the suite accepts a timeline only when idle time is charged to a "dflash." segment: ticks alone name only "tick"
    assert {
        "dflash.plan",
        "dflash.prebuild",
        "dflash.verify",
        "dflash.readback",
        "dflash.tree_commit",
        "dflash.return",
    } <= set(marks)


def test_plain_rounds_defer_the_drafter_ring_and_the_stream_stays_plain(
    tiny, dflash, monkeypatch
):
    """A round that drafted nothing appends no context to the drafter ring: its features wait and are appended, in order, before the
    row next drafts. Modes alternate plain / plain / plain / lane here, so the stash fills and drains; the tokens are the plain stream's."""
    lm, _ = tiny
    plain = [run(lm, [ids], max_tokens=12)[0][0] for ids in PROMPTS]
    pin_mode(monkeypatch, lambda steps: steps % 4 != 3)
    flushed = {"rows": 0, "deferred": 0}
    real_flush, real_defer = (
        fd.FlashNextDFlash._flush_ring,
        fd.FlashNextDFlash._defer_ring,
    )

    def flush(self, row):
        flushed["rows"] += int(bool(self._stash.get(id(row))))
        return real_flush(self, row)

    def defer(self, row, feats):
        flushed["deferred"] += int(feats.shape[1])
        return real_defer(self, row, feats)

    monkeypatch.setattr(fd.FlashNextDFlash, "_flush_ring", flush)
    monkeypatch.setattr(fd.FlashNextDFlash, "_defer_ring", defer)
    for ids, want in zip(PROMPTS, plain, strict=True):
        got, driver = run_dflash(lm, dflash, [ids], max_tokens=12)
        assert got[0] == want
        assert not driver.dflash._stash  # the stash drains with the row
    assert flushed["deferred"] > 0 and flushed["rows"] > 0


@pytest.mark.parametrize("pattern", ["plain", "mixed"])
def test_rounds_every_row_takes_plain_run_on_the_drivers_pipelined_path(
    tiny, dflash, monkeypatch, pattern
):
    """When every row's source is the plain step the driver runs it (the next step queued before this one is read), the lane's drafter
    ring catches up from the stashed features when a row drafts again, and the stream is the plain stream."""
    lm, _ = tiny
    plain = [run(lm, [ids], max_tokens=14)[0][0] for ids in PROMPTS]
    pin_mode(
        monkeypatch,
        lambda steps: True if pattern == "plain" else (steps // 5) % 2 == 0,
    )
    queued = {"n": 0}
    real_queue = RoundDriver._queue_ahead

    def queue_ahead(self, rows, draws):
        real_queue(self, rows, draws)
        queued["n"] += sum(r.ahead is not None for r in rows)

    monkeypatch.setattr(RoundDriver, "_queue_ahead", queue_ahead)
    for ids, want in zip(PROMPTS, plain, strict=True):
        got, driver = run_dflash(lm, dflash, [ids], max_tokens=14)
        assert got[0] == want
        assert driver.dflash.plain_steps > 0
        assert queued["n"] > 0  # plain steps queued the next before reading
        assert not driver.dflash._stash and not driver.dflash._held
    together, driver = run_dflash(lm, dflash, PROMPTS, max_tokens=14)
    assert [together[i] for i in range(len(PROMPTS))] == plain


def test_several_rows_queue_their_next_chains_before_the_readback(
    tiny, dflash, monkeypatch
):
    """Rows of one pack take their accepted prefix on the device and share one batched drafter forward for the next round before the host
    reads the verify back; the streams stay the plain streams."""
    lm, _ = tiny
    plain = [run(lm, [ids], max_tokens=12)[0][0] for ids in PROMPTS]
    pin_mode(monkeypatch, lambda steps: False)
    queued = []
    real = fd.FlashNextDFlash._queue_next

    def queue_next(self, rows, windows, results, draws, nodes):
        out = real(self, rows, windows, results, draws, nodes)
        queued.append((len(rows), len(out)))
        return out

    monkeypatch.setattr(fd.FlashNextDFlash, "_queue_next", queue_next)
    got, _ = run_dflash(lm, dflash, PROMPTS, max_tokens=12)
    assert [got[i] for i in range(len(PROMPTS))] == plain
    assert any(
        rows > 1 and n > 1 for rows, n in queued
    )  # more than one row queued in one round


def _lane():
    lane = object.__new__(fd.FlashNextDFlash)
    lane._burst_left, lane._burst_plain, lane._steps_in_mode = 0, True, 0
    lane._rate_plain = lane._rate_lane = None
    lane._lane_samples = 0
    lane._incumbent_plain = False
    return lane


def test_the_mode_is_the_measured_faster_one_and_the_other_is_tried_in_bursts():
    """Plain or lane is not modelled: each mode's tokens per ms a row is measured (a plain burst, then a lane burst), the faster is the
    incumbent, a rate only moves the incumbent by SWITCH_MARGIN, and every EXPLORE_EVERY steps the other mode runs a burst."""
    lane = _lane()
    assert (
        lane._plain_mode() is True and lane._burst_left == fd.PLAIN_BURST
    )  # nothing is known: a plain burst first
    lane._burst_left = 0
    lane._rate_plain = 0.10
    assert (
        lane._plain_mode() is False and lane._burst_left == fd.LANE_BURST
    )  # then a lane burst
    lane._burst_left, lane._rate_lane, lane._lane_samples = 0, 0.05, fd.LANE_SAMPLES
    assert lane._plain_mode() is True  # the lane earns less: plain is the incumbent
    lane._rate_lane = 0.103
    assert lane._plain_mode() is True  # within the margin: the incumbent stays
    lane._rate_lane = 0.20
    assert lane._plain_mode() is False  # the lane is clearly faster
    assert (
        lane._explore_interval() == 4 * fd.EXPLORE_EVERY
    )  # a mode at half the rate is tried a quarter as often
    for _ in range(4 * fd.EXPLORE_EVERY):
        mode = lane._plain_mode()
    assert (
        mode is True and lane._burst_left == fd.PLAIN_BURST
    )  # the incumbent lane steps for a while, then the other mode's burst


def test_the_dmtp_lane_keeps_committed_positions_for_the_head_and_the_head_catches_up_in_order():
    """A lane round commits positions the MTP head has not seen: their next tokens and HC states wait in ``_pending`` (and the round's own
    drafts are dropped); ``sync_head`` feeds them to the head cache in order, advances ``hn`` and leaves the head state at the last one."""
    import mlx.core as mx

    seen = []

    class Head:
        caches = {1: ["cache"]}

        def _sync(self, cache, keep):
            seen.append(("sync", keep))

        def _step(self, cache, tokens, hidden, delta):
            seen.append(("step", tokens.tolist(), hidden.shape))
            state = hidden * 10
            return hidden, state

    lane = object.__new__(fd.FlashNextDFlash)
    lane.head, lane._pending = Head(), {}
    row = SimpleNamespace(
        hslot=1,
        hn=5,
        req=SimpleNamespace(rope_delta=0),
        draft_dev="x",
        nd=3,
        drafts=[1],
    )
    row_key = id(row)
    lane.head.caches = {row_key: ["cache"]}
    lane._defer_head(row, [7, 8], mx.ones((2, 4)))
    lane._defer_head(row, [9], 2 * mx.ones((1, 4)))
    assert row.draft_dev is None and row.nd == 0 and row.drafts == []
    lane.sync_head([row])
    assert seen[0] == ("sync", 5)
    assert seen[1][1] == [[7, 8, 9]]
    assert row.hn == 8
    assert row.head_state.tolist() == [20.0] * 4
    assert lane._pending == {}
    lane.sync_head([row])  # nothing pending: nothing happens
    assert len(seen) == 2
