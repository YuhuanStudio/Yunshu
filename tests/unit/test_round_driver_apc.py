"""Round driver + APC prefix cache on a tiny random 4-bit Qwen3.5: a row whose
prompt prefix hits a stored checkpoint (target KV + GDN state + MTP head KV)
generates the tokens it would without the cache."""
# ruff: noqa: F811

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_apc_support import (  # noqa: F401,F811
    _manager,
    _run,
    a_prompt_without_media_tokens_skips_the_media_scans,
    mx,
    tiny,
)
from tests.support.round_driver_support import (
    N,
    _tiny,  # noqa: F401,F811
)

DOC = [(7 * i + 11) % 500 for i in range(700)]


@pytest.mark.parametrize("draft", [True, False])
def test_repeated_prompt_hits_and_matches(tiny, draft):
    lm, drafter = tiny
    dr = drafter if draft else None
    # a cold prefill with the cache on: the span plan (chunk grid plus the
    # prompt's checkpoints) is what a warm run continues
    ref = _run(lm, dr, [DOC], _manager())[0][0]
    apc = _manager()
    first, hits1, _ = _run(lm, dr, [DOC], apc)
    assert hits1 == [0] and first[0] == ref
    again, hits2, _ = _run(lm, dr, [DOC], apc)
    assert hits2[0] >= len(DOC) - 1 and again[0] == ref


def test_extension_of_a_stored_prefix_matches(tiny):
    """A longer prompt restores the checkpoint of a shorter one (on the chunk
    grid, so the spans after it are the cold spans) and continues exactly."""
    lm, drafter = tiny
    short = DOC[:513]  # checkpoints at 256, 512
    long = DOC + [(3 * i + 1) % 500 for i in range(200)]
    ref = _run(lm, drafter, [long], _manager())[0][0]
    apc = _manager()
    _run(lm, drafter, [short], apc)
    got, hits, _ = _run(lm, drafter, [long], apc)
    assert hits[0] in (256, 512)
    assert got[0] == ref


def test_partial_prefix_and_other_layouts_do_not_mix(tiny):
    lm, drafter = tiny
    apc = _manager()
    _run(lm, drafter, [DOC], apc)
    other = DOC[:300] + [(5 * i + 2) % 500 for i in range(300)]
    ref = _run(lm, drafter, [other], _manager())[0][0]
    got, hits, _ = _run(lm, drafter, [other], apc)
    assert got[0] == ref
    # a sampled row drafts like a greedy one: same layout, same entries
    _, hits, _ = _run(lm, drafter, [DOC], apc, sampled=True)
    assert hits[0] >= len(DOC) - 1
    # rows without a head keep their own entries
    apc = _manager()
    _run(lm, drafter, [DOC], apc)
    _, hits, _ = _run(lm, None, [DOC], apc)
    assert hits == [0]
    _, hits, _ = _run(lm, None, [DOC], apc)
    assert hits[0] >= len(DOC) - 1


def test_batch_of_hit_and_cold_rows_matches(tiny):
    """A restored row decodes in one batch with a cold row."""
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, drafter = tiny
    cold = [(13 * i + 5) % 500 for i in range(90)]
    ref = [_run(lm, drafter, [p], _manager())[0][0] for p in (DOC, cold)]
    apc = _manager()
    _run(lm, drafter, [DOC], apc)
    d = RoundDriver(
        lm, layer=layer_for(lm), drafter=drafter, stop_tokens=set(), chunk=128, apc=apc
    )
    hits = [d.add(Request(p, N, handle=i)) for i, p in enumerate((DOC, cold))]
    out = {0: [], 1: []}
    while d.busy():
        for e in d.step():
            out[e.handle].append(e.token)
    assert hits[0] > 0 and hits[1] == 0
    assert [out[0], out[1]] == ref


def test_driver_stores_only_planned_checkpoints_with_an_interval(tiny):
    """The checkpoint interval cuts spans at every multiple; only the last is a
    snapshot (with the final one). The driver used upstream's coordinator, which
    stored every one (22 vs 8.6 GiB at 2 x 32K)."""
    from yunshu_engine.apc_manager import YunshuAPCManager

    lm, drafter = tiny
    apc = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 128},
    )
    _run(lm, drafter, [DOC], apc)
    stored = sorted(len(e.token_ids) for e in apc._exact_cache.values())
    assert 0 < len(stored) <= 2, stored


def test_row_near_its_end_finishes_prefill_in_one_step(tiny):
    """Checkpoint cuts end a row's span for the step; the atoms after them used
    to take one multi-row step each, delaying the first token."""
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, drafter = tiny
    prompt = DOC[:530]
    ref = _run(lm, drafter, [prompt], _manager(), chunk=512)[0][0]
    d = RoundDriver(
        lm,
        layer=layer_for(lm),
        drafter=drafter,
        stop_tokens=set(),
        chunk=512,
        apc=_manager(),
    )
    d.add(Request(prompt, N, handle=0))
    first = d.step()
    assert [e.token for e in first][:1] == ref[:1]
    out = [e.token for e in first]
    while d.busy():
        out += [e.token for e in d.step()]
    assert out == ref


@pytest.mark.parametrize("draft", [True, False])
def test_long_atoms_keep_hit_equal_to_miss(tiny, draft):
    """With a coarser atom grid beyond ``long_from`` a restored session continues
    on the grid a cold prefill would have used."""
    from yunshu_engine.round_driver import driver as drv

    lm, drafter = tiny
    dr = drafter if draft else None
    short = DOC[:513]
    long = DOC + [(3 * i + 1) % 500 for i in range(200)]

    def run(prompts, apc):
        d = drv.RoundDriver(
            lm, layer=layer_for(lm), drafter=dr, stop_tokens=set(), chunk=128, apc=apc
        )
        d.long_from, d.long_chunk = 256, 256
        outs, hits = [], []
        for i, p in enumerate(prompts):
            hits.append(d.add(drv.Request(p, N, handle=i)))
            out = []
            while d.busy():
                out += [e.token for e in d.step()]
            outs.append(out)
        return outs, hits

    ref = run([long], _manager())[0][0]
    apc = _manager()
    run([short], apc)
    got, hits = run([long], apc)
    assert hits[0] in (256, 512)
    assert got[0] == ref


@pytest.mark.parametrize("draft", [True, False])
def test_exact_repeat_replays_the_final_block(tiny, draft):
    """The second identical prompt writes the stored final block back (no target
    forward for it) and generates the same tokens as the first and as a cold run;
    an MTP-head row re-absorbs the tail into its head from the stored hidden rows."""
    from yunshu_engine.round_driver import replay

    lm, drafter = tiny
    dr = drafter if draft else None
    ref = _run(lm, dr, [DOC], _manager())[0][0]
    replay.clear()
    apc = _manager()
    first, _, _ = _run(lm, dr, [DOC], apc)
    assert replay.stats()["stored"] == 1 and replay.stats()["replayed"] == 0
    again, _, _ = _run(lm, dr, [DOC], apc)
    assert replay.stats()["replayed"] == 1
    assert first[0] == ref and again[0] == ref
    replay.clear()


def test_a_request_that_is_not_to_be_stored_leaves_no_prompt_end(tiny):
    """``X-Yunshu-Cache-Store: off``: its final block is not kept, an earlier one stays and is still used."""
    from yunshu_engine.round_driver import replay
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, _ = tiny
    apc = _manager()

    def ask(prompt, store):
        d = RoundDriver(lm, layer=layer_for(lm), stop_tokens=set(), chunk=128, apc=apc)
        d.add(Request(prompt, N, handle=0, cache_store=store))
        out = []
        while d.busy():
            out += [e.token for e in d.step()]
        return out

    replay.clear()
    secret = [(7 * i + 3) % 500 for i in range(len(DOC))]
    ask(secret, False)
    ask(secret, False)
    assert not replay._STORE and replay.stats()["stored"] == 0
    first = ask(DOC, True)
    kept = dict(replay._STORE)
    assert len(kept) == 1
    ask(secret, False)
    assert ask(DOC, False) == first and replay.stats()["replayed"] == 1
    assert dict(replay._STORE) == kept
    replay.clear()


def test_prompts_that_are_not_to_be_stored_leave_the_shared_head_of_others_alone(tiny):
    """Two sessions share 400 tokens; eight opted-out side calls between them change nothing of what the second one stores."""
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, _ = tiny

    def stored(side_calls):
        apc = YunshuAPCManager(
            num_blocks=64,
            block_size=16,
            prefill_alignment=64,
            overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 1024},
        )
        apc._memory_headroom = lambda: 64 << 30
        apc.exact_cache_min_tokens = 4

        def ask(prompt, store):
            d = RoundDriver(
                lm, layer=layer_for(lm), stop_tokens=set(), chunk=128, apc=apc
            )
            d.add(Request(prompt, 2, handle=0, cache_store=store))
            while d.busy():
                d.step()
            d.flush_checkpoints()

        ask(DOC, True)
        for i in range(side_calls):
            ask([(11 * j + i) % 500 for j in range(600)], False)
        ask(DOC[:400] + [7] * 300, True)
        recent = [len(p) for p in apc.__dict__["_recent_prompts"]]
        return sorted(len(e.token_ids) for e in apc._exact_cache.values()), recent

    clean = stored(0)
    assert 384 in clean[0], "the shared head is a checkpoint"
    assert stored(8) == clean


def test_lone_row_checkpoints_are_deferred_then_flushed(tiny):
    """A lone row's checkpoint stores are captured (not copied) inside its prefill step and
    published by flush_checkpoints; a request added afterwards hits them and matches a cold run;
    a removed row's captures are discarded."""
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    def yunshu_manager():
        return YunshuAPCManager(
            num_blocks=64,
            block_size=16,
            overrides={
                "memory_max_gb": 1,
                "checkpoint_entries": 4,
                "checkpoint_interval_tokens": 256,
            },
        )

    lm, _ = tiny
    ref = _run(lm, None, [DOC], yunshu_manager())[0][0]
    apc = yunshu_manager()
    d = RoundDriver(lm, layer=layer_for(lm), stop_tokens=set(), chunk=128, apc=apc)
    d.add(Request(DOC, N, handle=0))
    flushed = []
    real = d.flush_checkpoints
    d.flush_checkpoints = lambda apcs=None: (
        flushed.append(len(d._deferred_apcs)),
        real(apcs),
    )
    out = []
    while d.busy():
        out += [e.token for e in d.step()]
    assert out == ref
    assert any(n for n in flushed)  # something was captured and later flushed
    d.flush_checkpoints = real
    d.flush_checkpoints()
    again = d.add(Request(DOC, N, handle=1))
    assert again >= len(DOC) - 1  # the deferred checkpoint was published

    d2 = RoundDriver(
        lm, layer=layer_for(lm), stop_tokens=set(), chunk=128, apc=yunshu_manager()
    )
    d2.add(Request(DOC, N, handle="x"))
    while d2.busy() and not d2._deferred_apcs:
        d2.step()
    assert d2._deferred_apcs
    d2.remove("x")
    assert not d2._deferred_apcs


def test_row_reports_its_planned_checkpoints(tiny):
    """The runner's prefix single-flight asks the driver which checkpoints a row will publish."""
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, _ = tiny
    apc = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 4,
            "checkpoint_interval_tokens": 256,
        },
    )
    d = RoundDriver(lm, layer=layer_for(lm), stop_tokens=set(), chunk=128, apc=apc)
    handle = object()
    d.add(Request(DOC, N, handle=handle))
    salt, points = d.planned_checkpoints(handle)
    assert points and all(0 < p < len(DOC) for p in points) and salt == d.rows[0].salt
    assert d.planned_checkpoints(object()) is None


def test_media_prompt_checkpoints_avoid_media_spans_and_hits_match_cold(tiny):
    """With placeholder (media) tokens in the prompt, no planned checkpoint cuts the media span, a
    repeat restores a prefix that leaves a text-only suffix, and its tokens equal the cold run's
    (the prompt travels as embeddings + positions, as a media prompt does)."""
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, _ = tiny
    media_id = 499
    prompt = list(DOC)
    prompt[100:120] = [media_id] * 20  # the placeholder span
    embeds = lm.model.embed_tokens(mx.array(prompt, dtype=mx.int32))
    pos = mx.tile(mx.arange(len(prompt), dtype=mx.int32)[None, :], (3, 1))

    def manager():
        return YunshuAPCManager(
            num_blocks=64,
            block_size=16,
            overrides={
                "memory_max_gb": 1,
                "checkpoint_entries": 4,
                "checkpoint_interval_tokens": 256,
            },
        )

    def run(apc, driver=None):
        d = driver or RoundDriver(
            lm, layer=layer_for(lm), stop_tokens=set(), chunk=64, apc=apc
        )
        d._media_ids = {media_id}
        h = object()
        hit = d.add(Request(prompt, N, handle=h, embeds=embeds, position_ids=pos))
        planned = d.planned_checkpoints(h)
        out = []
        while d.busy():
            out += [e.token for e in d.step()]
        return out, hit, planned, d

    cold, hit0, planned, d = run(manager())
    assert hit0 == 0
    assert planned is not None
    assert all(not (100 < c < 120) for c in planned[1])  # never inside the media span
    d.flush_checkpoints()  # the runner flushes after the first token
    again, hit1, _, _ = run(d._apc_manager, driver=None)
    # a restored prefix covers the whole placeholder span
    assert hit1 >= 120
    assert again == cold


def test_deferred_checkpoints_stay_lazy_while_the_row_prefills(tiny):
    """A lone row's captured checkpoints are not flushed at the start of its next prefill step (a
    flush is a context-sized copy on the first-token path); they are published once the row has its
    first token."""
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, _ = tiny
    apc = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 4,
            "checkpoint_interval_tokens": 256,
        },
    )
    d = RoundDriver(lm, layer=layer_for(lm), stop_tokens=set(), chunk=64, apc=apc)
    d.add(Request(DOC, N, handle=object()))
    captured_while_prefilling = 0
    while d.busy() and d.rows[0].pending is None:
        d.step()
        if d.rows and d.rows[0].pending is None and d._deferred_apcs:
            captured_while_prefilling += 1
    assert (
        captured_while_prefilling >= 1
    )  # a checkpoint was captured and kept lazy mid-prefill
    d.step()  # the first token was handed out: this step start flushes
    assert not d._deferred_apcs


def test_a_newcomer_defers_its_stores_beside_a_streaming_row(tiny):
    """SPEC-65b Q2: a row's checkpoint stores defer beside ANY other row, not only a lone one.
    The old len(rows)==1 restriction paid the copy synchronously on the driver thread between
    spans (the 1107 ms store; production 00:23's row-end store 3438 ms).

    Deterministic beside the streaming row (it failed under the full 12-worker suite and passed
    serial -- the -n 12 pacing is the race): the decode credit is ``decode_quantum(wall time of
    the prefill step)``, so twelve concurrent workers stretched the prefill/decode cadence and
    moved A's checkpoint-crossing spans around relative to the observation window. The credit
    is pinned to zero after every step, so the cadence is explicit -- A's capped prefill rounds
    interleave one-for-one with B's decode rounds -- B's 400-token length finish lands far
    past A's whole prefill, and the loop ends on the observation, never on pacing."""
    import logging

    from yunshu_engine import engagement
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver import replay
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, _ = tiny
    apc = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 4,
            "checkpoint_interval_tokens": 256,
        },
    )
    # D16 (the support _manager() carries the same stub): the host's free memory is what
    # admission and the store refusals read, and on a helper running twelve xdist workers
    # that reading is noise. This test is about the defer path beside a streaming row, not
    # about the host's memory. SPEC-65c Q3: the test failed 3/3 under the full suite at
    # -n 12 ("never deferred in 404 steps") and passed in isolation; the two mechanisms
    # reproducible in one process (a 1 MiB headroom, a leaked YUNSHU_APC_MEMORY_GB) were
    # ruled out by a forced-mechanism repro -- both deferred fine. The stub removes the
    # documented host-memory variance class; the assert message below names the state if a
    # future run still misses the observation.
    apc._memory_headroom = lambda: 64 << 30
    d = RoundDriver(lm, layer=layer_for(lm), stop_tokens=set(), chunk=128, apc=apc)
    d.add(Request(DOC[:64], 400, handle="B"))  # the streaming row
    warmup = 0
    while not d.batch.rows and warmup < 20:
        d.step()  # B prefills, hands out its first token and joins the decode batch
        d._decode_credit = 0.0  # the explicit cadence covers the warmup too
        warmup += 1
    assert d.batch.rows, "B never joined the decode batch"
    d.add(Request(DOC, 8, handle="A"))  # the newcomer beside it
    store_counters = ("apc_store_dropped_store_failed", "apc_reference_capture")
    counters_before = {
        name: (engagement.snapshot().get(name) or {}).get("count", 0)
        for name in store_counters
    }
    # Beside another row the newcomer's stores must go through the defer path (lazy captures),
    # not the synchronous copy the old len(rows)==1 restriction forced between spans. A's
    # captures stay lazy from its first planned checkpoint until its own first-token gate; we
    # observe that lazy state while B (the other row) is present. Whether A is mid-prefill or has
    # just emitted at that instant is pacing-dependent (M3 and M5 differ), so we do not pin A's
    # pending state -- only that its captures are lazy beside a second row.
    a_apc = None
    deferred_beside = 0
    steps = 0
    row_a = row_b = None
    # SPEC-65c Q3 (the flake recurred at -n 12 on the Q2 tip with the same "never deferred
    # in 404 steps" signature): the end-state fields below read AFTER the rows are gone
    # (row_a None -> every field blank), so the deciding state is latched WHILE A is alive,
    # every _deferred_apcs append is recorded (the driver may rebind the list at a full
    # flush), and the round driver's own log lines plus any WARNING+ are captured -- the
    # failed run's logs were never preserved, which is what kept the mechanism unconfirmed.
    latched = None

    class _AppendRecorder(list):
        def __init__(self, inner):
            super().__init__(inner)
            self.events: list = []

        def append(self, x):
            self.events.append((len(self), id(x)))
            super().append(x)

    recorder = _AppendRecorder(d._deferred_apcs)
    d._deferred_apcs = recorder
    captured: list = []

    class _Capture(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING or record.name.startswith(
                "yunshu_engine.round_driver"
            ):
                captured.append(
                    f"{record.name.split('.')[-1]}:{record.levelno}:{record.getMessage()[:150]}"
                )
                if len(captured) > 300:
                    del captured[:-150]

    handler = _Capture()
    logging.getLogger().addHandler(handler)
    try:
        while d.busy() and steps < 2500:
            d.step()
            d._decode_credit = (
                0.0  # pin the cadence: credit = decode_quantum(wall) made the
            )
            # prefill/decode interleaving load-dependent (the -n 12 flake class)
            steps += 1
            row_a = next((r for r in d.rows if r.req.handle == "A"), None)
            row_b = next((r for r in d.rows if r.req.handle == "B"), None)
            if row_a is None or row_b is None:
                continue
            latched = {
                "step": steps,
                "apc_none": row_a.apc is None,
                "cache_store": getattr(row_a.req, "cache_store", None),
                "ckpts": list(row_a.ckpts or ()),
                "reference_only": getattr(row_a.req, "reference_only", None),
                "reference_point": row_a.reference_point is not None,
                "deferred_pending": len(
                    getattr(row_a.apc, "_deferred_checkpoints", None) or ()
                ),
            }
            a_apc = a_apc if a_apc is not None else row_a.apc
            if a_apc in d._deferred_apcs:  # lazy beside B, not copied synchronously
                deferred_beside += 1
                break
    finally:
        logging.getLogger().removeHandler(handler)
    # SPEC-65c Q3: the failure message names the state that decides the defer path, so a
    # future full-suite miss self-diagnoses instead of costing another instrumented run.
    assert deferred_beside, (
        f"A's stores never deferred beside the streaming row in {steps} steps: "
        f"latched={latched} "
        f"final_ckpts={list(row_a.ckpts) if row_a is not None else None} "
        f"final_apc_none={row_a is not None and row_a.apc is None} "
        f"deferred_apcs={len(d._deferred_apcs)} "
        f"recorder_events={recorder.events[-6:]} "
        f"replay_entries={len(replay._STORE)} "
        f"store_counter_deltas="
        f"{ {k: (engagement.snapshot().get(k) or {}).get('count', 0) - v for k, v in counters_before.items()} } "
        f"captured_log={captured[-8:]}"
    )


def test_a_rows_captures_publish_at_its_own_first_token_beside_a_still_prefilling_row(
    tiny,
):
    """SPEC-65b Q2: the per-row flush point. A's deferred captures publish when A hands out its
    first token even while C is still prefilling -- the old all-rows gate stayed closed and
    pinned both rows' capture graphs for the whole concurrent prefill. The published
    checkpoints still hit afterwards. B (streaming) makes the prefill multi-span, so A and C
    are still prefilling when each hands out its first token."""
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, _ = tiny
    apc = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={
            "memory_max_gb": 1,
            # three rows store ~9 checkpoints between them; the default cap of 4 would evict
            # the very entries the final hit check reads (and C's four land in ONE flush)
            "checkpoint_entries": 16,
            "checkpoint_interval_tokens": 256,
        },
    )
    d = RoundDriver(lm, layer=layer_for(lm), stop_tokens=set(), chunk=128, apc=apc)
    # C's prompt is disjoint from DOC's: a shared prefix would make C's longer checkpoints
    # legitimately supersede A's on the same prefix line, and the final hit check reads A's
    long_c = [(13 * i + 5) % 500 for i in range(1400)]
    d.add(Request(DOC[:64], 150, handle="B"))  # streams through both prefills
    for _ in range(6):
        d.step()
    d.add(Request(DOC, 8, handle="A"))  # 700 tokens: ~6 capped spans beside B
    d.add(Request(long_c, 4, handle="C"))  # 1400 tokens: ~11 capped spans beside B
    a_apc = c_apc = None
    moment = 0
    steps = 0
    while d.busy() and steps < 2500:
        d.step()
        steps += 1
        row_a = next((r for r in d.rows if r.req.handle == "A"), None)
        row_c = next((r for r in d.rows if r.req.handle == "C"), None)
        if row_a is None or row_c is None:
            continue
        a_apc = a_apc if a_apc is not None else row_a.apc
        c_apc = c_apc if c_apc is not None else row_c.apc
        if (
            moment == 0
            and a_apc is not None
            and row_a.pending is not None  # A handed out its first token
            and row_c.pending is None  # C is still prefilling
            and a_apc in d._deferred_apcs
        ):
            deferred_before = list(d._deferred_apcs)
            d.step()  # this step's start runs the per-row gate
            moment = steps
            assert a_apc not in d._deferred_apcs, (
                "A's captures must publish at A's own first token"
            )
            row_c = next((r for r in d.rows if r.req.handle == "C"), None)
            assert row_c is not None and row_c.pending is None, (
                "C must still be prefilling to prove the point"
            )
            if c_apc in deferred_before:
                assert c_apc in d._deferred_apcs, (
                    "C's own captures stay lazy until C emits"
                )
            break
    assert moment, f"A never emitted beside a still-prefilling C in {steps} steps"
    while d.busy() and steps < 4000:
        d.step()
        steps += 1
    assert not d._deferred_apcs  # everything published by the end
    # the concurrent run's checkpoints are in the prefix cache: a repeat hits them
    again = d.add(Request(DOC, 4, handle="D"))
    assert again >= len(DOC) - 1


def test_flush_checkpoints_publishes_only_the_coordinators_given(tiny):
    """The per-row flush point's subset semantics (SPEC-65b Q2): flush_checkpoints(apcs)
    publishes exactly those rows' captures; None publishes all of them (the admission lookup,
    the preempted-row path and the runner's single-job protocol)."""
    from yunshu_engine.round_driver.driver import RoundDriver

    lm, _ = tiny
    d = RoundDriver(lm, layer=layer_for(lm), stop_tokens=set(), chunk=64)

    class FakeApc:
        def __init__(self):
            self.flushed = 0

        def flush_deferred_checkpoints(self):
            self.flushed += 1

    a1, a2 = FakeApc(), FakeApc()
    d._deferred_apcs = [a1, a2]
    d.flush_checkpoints([a1])
    assert a1.flushed == 1 and a2.flushed == 0
    assert d._deferred_apcs == [a2]
    d.flush_checkpoints()
    assert a2.flushed == 1 and d._deferred_apcs == []


def test_a_prompt_without_media_tokens_skips_the_media_scans(tiny, monkeypatch):
    a_prompt_without_media_tokens_skips_the_media_scans(tiny, monkeypatch)
