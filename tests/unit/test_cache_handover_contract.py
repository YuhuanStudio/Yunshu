"""Contract: a cache handed over is owned. For every function that hands prompt-cache cells to a row, a store, the SSD writer
or another request, and every cache class the served families use: step every row that got (or kept) cells the way decode does,
then require

* each holder that does not step (stored entry, queued write, captured checkpoint) to read the bytes, offsets and state lists
  it had at the hand-over, and
* each row that steps to read what the same steps give a copy that shares nothing with anyone.

SPEC-67 served later recurrent states and stored them under the wrong key while 27K tests and the quality gate passed: no test
stepped a real ``ArraysCache`` after handing it over. The cells here are real classes (tests/support/cache_cells.py); a
combination a function refuses is listed in DECLINES, and ``test_every_function_that_touches_cells_is_classified`` fails when
the engine grows a new function that handles cells until it is covered here or its reason is written down."""

from __future__ import annotations

import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import (  # noqa: E402
    APCExactCacheEntry,
    _clone_prompt_cache_for_apc,
    _sequence_hash,
    reserve_checkpoint_capacity,
)
from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from tests.support import cache_cells as cells  # noqa: E402
from tests.support.cache_cells import (
    KINDS,
    N,
    contents,
    decode,
    isolated,
    make,
)  # noqa: E402
from tests.support.qsa_segments import install_reader  # noqa: E402
from yunshu_engine import apc_manager as apm  # noqa: E402
from yunshu_engine import apc_reference, settings  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap  # noqa: E402
from yunshu_engine.round_driver import replay  # noqa: E402

BLOCK = 16
TOKENS = tuple(range(1, N + 1))
PROMPT = tuple(range(1, N + 9))  # the next turn: TOKENS + 8


class DeclinedError(Exception):
    """The function refused this cell class (it returned None / False and handed nothing over)."""


class Env:
    """What a hand-over may need: a manager with an SSD tier whose writer waits on ``gate``."""

    def __init__(self, tmp_path):
        self.gate = threading.Event()
        self.disk = apm.SpillDiskStore(
            tmp_path / "apc", namespace="own", num_workers=1, max_bytes=1 << 30
        )
        self.disk.queue_max_bytes = 1 << 30
        self.mgr = apm.YunshuAPCManager(
            num_blocks=64,
            block_size=BLOCK,
            disk=self.disk,
            overrides={"memory_max_gb": 1},
            persist_on_store=True,
        )
        self.mgr._memory_headroom = lambda: 64 << 30
        coord = object.__new__(apm._Coordinator)
        coord.manager, coord.model = self.mgr, None
        coord.plan = SimpleNamespace(
            restorable=True, strategy="checkpoint", legacy_mode="exact"
        )
        self.coord = coord

    def key(self, tokens=TOKENS):
        return _sequence_hash(tuple(tokens), 0, BLOCK)

    def occupy_writer(self):
        """The writer is busy with another conversation's file: whatever is queued next has not started."""
        other = (7,) * N
        assert self.disk.write_now(self.key(other), other, 0, make("kv"))

    def file(self, tokens=TOKENS):
        """What a later restore reads from the file of ``tokens``: the queued write runs now."""
        self.gate.set()
        self.disk.flush()
        got = self.disk.load_exact_cache(self.key(tokens))
        return None if got is None else contents(got[2])

    def entry(self, tokens=TOKENS):
        return self.mgr._exact_cache[self.key(tokens)].prompt_cache

    def close(self):
        self.gate.set()
        self.disk.close()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("APC_DISK_MIN_FREE_RAM_GB", "0")
    device = mx.default_device()
    mx.set_default_device(mx.cpu)  # ownership is host-side: the same arrays, no GPU
    for name, value in (
        ("index_step", 8),
        ("seg_min", 16),
        ("seg_tail", 8),
        ("seg_rows_max", 2),
    ):
        monkeypatch.setattr(cap, name, value)
    install_reader(monkeypatch)
    installed = getattr(
        cap._language().QSAKVCache.__dict__.get("update_indexer"),
        "_yunshu_index_capacity",
        False,
    )
    cap.install()
    e = Env(tmp_path)
    real = apm.SpillDiskStore._write_payload_impl

    def impl(self, shard_id, block_hashes, payload):
        if threading.current_thread().name.startswith("apc-disk-"):
            assert e.gate.wait(30), "the test never opened the writer gate"
        return real(self, shard_id, block_hashes, payload)

    monkeypatch.setattr(apm.SpillDiskStore, "_write_payload_impl", impl)
    yield e
    e.close()
    replay.clear()
    settings.clear_overrides()
    if not installed:
        cap.uninstall()
    mx.set_default_device(device)


# ---- the hand-overs: each returns (frozen, rows). frozen: {who: callable -> contents}, rows: {who: cache list that steps} ---------


def _need(cache):
    if cache is None or cache is False or any(c is None for c in cache):
        raise DeclinedError
    return cache


def store_clone(env, live):
    """A row stores a copying checkpoint and goes on (upstream store_exact_cache's clone)."""
    stored = _need(_clone_prompt_cache_for_apc(live))
    return {"entry": lambda: contents(stored)}, {"row": live}


def restore_clone(env, entry):
    """Two rows restore one RAM entry (a clone with room for the prompt)."""
    a = _need(_clone_prompt_cache_for_apc(entry, min_capacity_tokens=len(PROMPT)))
    b = _need(_clone_prompt_cache_for_apc(entry, min_capacity_tokens=len(PROMPT)))
    return {"entry": lambda: contents(entry)}, {"row a": a, "row b": b}


def ssd_promotion(env, loaded):
    """An SSD hit: the loaded cache goes to the row, a copy stays in RAM."""
    token = apm._DISK_RESTORE.set([None])
    try:
        for c in loaded:
            reserve_checkpoint_capacity(
                c, min_capacity_tokens=len(PROMPT), eval_targets=[]
            )
        stored = _need(_clone_prompt_cache_for_apc(loaded))
    finally:
        apm._DISK_RESTORE.reset(token)
    return {"entry": lambda: contents(stored)}, {"row": loaded}


def ram_lookup(env, live):
    """The real store, then two real lookups of the next turn; the entry's SSD write is queued all the while."""
    env.occupy_writer()
    if not env.mgr.store_exact_cache(list(TOKENS), live):
        raise DeclinedError
    got = [env.mgr.lookup_exact_cache(list(PROMPT)) for _ in range(2)]
    assert [n for _, n in got] == [N, N]
    entry = env.entry()
    return (
        {"entry": lambda: contents(entry), "file": env.file},
        {"live": live, "row a": got[0][0], "row b": got[1][0]},
    )


def ssd_lookup(env, live):
    """Stored, written, dropped from RAM, restored from the file by a row, then by a second one from the promoted entry."""
    if not env.mgr.store_exact_cache(list(TOKENS), live):
        raise DeclinedError
    if env.file() is None:
        raise DeclinedError
    env.mgr._exact_cache.clear()
    got = [env.mgr.lookup_exact_cache(list(PROMPT)) for _ in range(2)]
    if got[0][1] == 0:
        raise DeclinedError
    assert [n for _, n in got] == [N, N]
    entry = env.entry()
    return {"entry": lambda: contents(entry)}, {"row a": got[0][0], "row b": got[1][0]}


def deferred_capture(env, live, alias=True):
    """A checkpoint captured lazily during prefill and evaluated after the row's first tokens."""
    targets: list = []
    got = [
        apm._alias_or_clone(
            c, min_capacity_tokens=None, eval_targets=targets, alias=alias
        )
        for c in live
    ]
    _need(got)

    def flushed():
        apm.materialize([targets])
        return contents(got)

    return {"checkpoint": flushed}, {"row": live}


def deferred_capture_head(env, live):
    """The MTP head's cells of the same checkpoint: the head trims them, so they are copied."""
    return deferred_capture(env, live, alias=False)


def deferred_store(env, live):
    """The coordinator's capture, the row steps, then the flush stores it (and queues its SSD write)."""
    env.occupy_writer()
    env.coord.defer_checkpoint_stores = True
    if not env.coord.store_checkpoint(list(TOKENS), live, alias_leading=len(live)):
        raise DeclinedError

    def flushed():
        env.coord.flush_deferred_checkpoints()
        return contents(env.entry())

    return {"entry": flushed, "file": env.file}, {"row": live}


def deferred_store_over_budget(env, live):
    """The same for a checkpoint larger than the RAM tier: the capture itself goes to the writer, no entry stays."""
    from yunshu_engine.kernels.int8_kv import is_int8_cache

    if any(is_int8_cache(c) for c in live):
        raise DeclinedError  # not deferrable: stored synchronously, after joining the writer's queue
    env.occupy_writer()
    env.mgr.memory_max_bytes = 1
    env.mgr._tier_unreliable = lambda size: False
    env.coord.defer_checkpoint_stores = True
    if not env.coord.store_checkpoint(list(TOKENS), live, alias_leading=len(live)):
        raise DeclinedError

    def flushed():
        env.coord.flush_deferred_checkpoints()
        assert env.key() not in env.mgr._exact_cache
        decode(live, 300)  # the row steps on between the flush and the write too
        return env.file()

    return {"file": flushed}, {"row": live}


def queued_write(env, live):
    """``write_now``: the SSD writer owns what it was given while the caller's cells step on (an adopted tip does)."""
    env.occupy_writer()
    if not env.disk.write_now(env.key(), TOKENS, 0, live):
        raise DeclinedError
    return {"file": env.file}, {"row": live}


def inflight_serve(env, source):
    """Two requests served from one write still in flight."""
    env.occupy_writer()
    if not env.disk.write_now(env.key(), TOKENS, 0, source):
        raise DeclinedError
    hit = env.disk.serveable_prefix_write(list(PROMPT), 0, 0, len(PROMPT) - 1)
    assert hit is not None and hit[0] == N
    a, _, _ = env.mgr._apply_inflight_serve(hit, PROMPT)
    b, _, _ = env.mgr._apply_inflight_serve(hit, PROMPT)
    return (
        {
            "entry": lambda: contents(source),
            "payload": lambda: contents(hit[1]),
            "file": env.file,
        },
        {"row a": a, "row b": b},
    )


def adoption(env, tip):
    """A row adopts the resident tip while the tip's SSD write is queued behind another file."""
    env.occupy_writer()
    if not env.mgr.store_exact_cache(list(TOKENS), tip, _owned=True):
        raise DeclinedError
    got = env.mgr._try_adopt_exact_entry(PROMPT, (), {}, N)
    if got is None:
        raise DeclinedError
    return {"file": env.file}, {"row": got[0]}


def adoption_retracted(env, tip):
    """The driver refused an adopted hit: the entry goes back whole, and the next lookup's row steps."""
    env.mgr.persist_on_store = False
    if not env.mgr.store_exact_cache(list(TOKENS), tip, _owned=True):
        raise DeclinedError
    got = env.mgr._try_adopt_exact_entry(PROMPT, (), {}, N)
    if got is None:
        raise DeclinedError
    _key, entry = env.mgr.__dict__["_adopt_retired"]
    back = entry.prompt_cache
    row = _need(_clone_prompt_cache_for_apc(back, min_capacity_tokens=len(PROMPT)))
    return {"entry": lambda: contents(back)}, {"row": row}


def reference_snapshot(env, live):
    """``apc_reference``: a snapshot aliases the live buffers and is sealed after the row finished."""
    snaps = _need([apc_reference.snapshot(c, N) for c in live])
    return {"snapshot": lambda: contents([apc_reference.seal(s, N) for s in snaps])}, {
        "row": live
    }


def _driver(slot: bool):
    """A RoundDriver with only what the reference checkpoints read: its own methods run, no model is loaded."""
    from yunshu_engine.round_driver.driver import RoundDriver

    d = object.__new__(RoundDriver)
    d.layer = SimpleNamespace(
        caps=SimpleNamespace(slot_decode=slot), apc_view=lambda cache: cache
    )
    d._republishes = lambda: slot
    return d


def _reference(env, live, mode, joined=None):
    from yunshu_engine.kernels.int8_kv import is_int8_cache

    if any(is_int8_cache(c) for c in live):
        raise DeclinedError  # captured during prefill, whose cells are bf16 (int8 after the join: reference_quantized)
    env.occupy_writer()
    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 1e-9)
    driver = _driver(slot=mode == "join")
    kv = make("kv-spare")[
        0
    ]  # the size gate counts K/V rows: a recurrent-only row has none
    row = SimpleNamespace(
        reference_point=None,
        restore_point=None,
        apc=env.coord,
        ckpts=[N],
        cache=[*live, kv],
        mtp_cache=None,
        salt=0,
        finished=True,
        req=SimpleNamespace(ids=list(PROMPT), reference_only=False),
    )
    if not driver._reference_capture(row, N):
        raise DeclinedError
    if joined is not None:
        row.cache = [*joined, kv]

    def published():
        driver._republish_reference(row, list(row.cache))
        entry = env.mgr._exact_cache.get(env.key())
        return None if entry is None else contents(entry.prompt_cache[: len(live)])

    def written():
        got = env.file()
        return None if got is None else got[: len(live)]

    return {"entry": published, "file": written}, {"row": joined or live}


def reference_quantized(env, live):
    """An int8 row (YUNSHU_KV_PRECISION) on the generic layer: captured from its bf16 prefill cells, quantized at the join,
    its int8 buffers move into the checkpoint when it has finished."""
    from yunshu_engine.kernels.int8_kv import DequantKVCache

    if any(type(c) is not KVCache for c in live):
        raise DeclinedError
    joined = [DequantKVCache.from_kv(c) for c in live]
    want = contents([DequantKVCache.from_kv(c) for c in live])
    frozen, rows = _reference(env, live, "end", joined=joined)
    return {"entry": (frozen["entry"], want)}, rows


def reference_end(env, live):
    """A row decoding in its own caches: captured at N, its buffers move into the checkpoint when it has finished."""
    return _reference(env, live, "end")


def reference_join(env, live):
    """A row whose buffers the decode batch copies: the same at the join, after the rest of its prefill."""
    return _reference(env, live, "join")


def _standing(env, caches, spare):
    from yunshu_engine import batch_runner as br
    from yunshu_engine.kernels import buffer_cache

    plan = br._standing_plan(caches)
    if plan != spare:
        raise DeclinedError
    ids = list(TOKENS)
    job = SimpleNamespace(ids=ids[:-4], generated=ids[-4:], apc_salt=0)
    group = SimpleNamespace(gen=SimpleNamespace(apc=env.coord), driver_salt=0)
    env.occupy_writer()
    owned = plan == "copy"
    limit = buffer_cache._STATE["limit"]
    buffer_cache._STATE["limit"] = (
        0  # the one standing reply is independent of the allocator pool
    )
    try:
        assert br.BatchRunner._store_decode_cache(
            group, job, caches=caches, salt=0, owned=owned
        )
        assert br._stage_standing(group, job, caches, copy=owned)
    finally:
        buffer_cache._STATE["limit"] = limit
    hit = env.coord._lookup_decode_tail(
        list(PROMPT), extra_hash=0, suffix_is_text_only=lambda n: True
    )
    assert hit["standing"] and hit["prefix_len"] == N
    entry = env.entry()
    return (
        {"entry": lambda: contents(entry), "file": env.file},
        {"row": hit["warm_cache"]},
    )


def standing_copy(env, caches):
    """A finished reply is stored as it is and a copy with room stands for the follow-up."""
    return _standing(env, caches, "copy")


def standing_own(env, caches):
    """A finished reply with room: the store copies it and the reply's own cells stand for the follow-up."""
    for c in caches:
        if type(c) is KVCache:
            c.keys, c.values = (
                mx.concatenate([a[..., :N, :], mx.zeros((1, 2, 2048, 64), a.dtype)], 2)
                for a in (c.keys, c.values)
            )
    return _standing(env, caches, "own")


def restore_point(env, warm):
    """A row that resumed a standing reply keeps the state it resumed from and stores it at its join."""
    row = SimpleNamespace(
        apc=env.coord,
        salt=0,
        req=SimpleNamespace(ids=list(PROMPT), cache_store=True),
    )
    driver = _driver(slot=True)
    row.restore_point = driver._restore_point(row, warm, N)
    if row.restore_point is None:
        raise DeclinedError

    def published():
        driver._republish_restore(row, list(warm))
        return contents(env.entry())

    return {"entry": published, "file": env.file}, {"row": warm}


def merge_rows(env, source):
    """The upstream batch path's private row over a restored cache."""
    env.mgr.memory_plan.lengths = [N + 64]
    merged = [
        apm.single_native_arrays_row(c) if type(c) is ArraysCache else None
        for c in source
    ]
    return {"source": lambda: contents(source)}, {"row": _need(merged)}


def warm_demotion(env, entry):
    """The WARM tier compresses an evicted entry on its own thread while the entry's cells step on."""
    from yunshu_engine.apc_warm import WarmTier

    warm = WarmTier(budget_bytes=1 << 28, mode="lossless")
    started, go = threading.Event(), threading.Event()
    real = warm._encode_lossless

    def slow(staged):
        started.set()
        assert go.wait(30)
        return real(staged)

    warm._encode_lossless = slow
    if not warm.demote(1, APCExactCacheEntry(TOKENS, 0, entry)):
        raise DeclinedError

    def taken():
        go.set()
        for f in list(warm._inflight.values()):
            f.future.result(30)
        warm.drain()
        got = warm.take(1)
        return None if got is None else contents(got[0])

    return {"warm": taken}, {"evicted cells": entry}


def anchor_views(env, long):
    """A shorter checkpoint of the same prompt is stored as views of the longer one, which a row then adopts."""
    short_tokens = TOKENS[: N // 2]
    short = isolated(long)
    for c in short:
        if type(c) is not KVCache and type(c) not in apm._extra_defer_types():
            raise DeclinedError
        cells.trim(c, N - N // 2)
        c.keys, c.values = c.keys[..., : N // 2, :], c.values[..., : N // 2, :]
    want = contents(short)
    views = apm.share_prefix_rows(
        [(short_tokens, short, 0, [], 1), (TOKENS, long, 0, [], 1)]
    )
    if not views:
        raise DeclinedError
    mx.eval(views)
    assert contents(short) == want
    return {"short": (lambda: contents(short), want)}, {"row": long}


def replay_block(env, live):
    """The prompt-end replay block: kept from one row, written into two later ones."""
    if any(
        type(c) not in (ArraysCache, KVCache, *apm._extra_defer_types()) for c in live
    ):
        raise DeclinedError
    replay.clear()
    later = [isolated(live) for _ in range(3)]
    for c in live:
        cells.decode_step(c, 40, t=2)
    replay.store("k", live, N, N + 2, mx.zeros((2, 4)), [])
    entry = replay.lookup("k", later[0], N, N + 2)
    if entry is None:
        raise DeclinedError
    after = contents(live)
    replay.restore(entry, "k", later[0])
    replay.restore(entry, "k", later[1])

    def again():
        replay.restore(entry, "k", later[2])
        return contents(later[2])

    return (
        {"block": (again, after)},
        {"row": live, "row a": later[0], "row b": later[1]},
    )


def quantized_join(env, source, kind="int8"):
    """Joining the decode batch with a lossy KV option builds the row's quantized cell from a bf16 one."""
    from yunshu_engine.kernels.int8_kv import DequantKVCache
    from yunshu_engine.kernels.quant_kv import QuantRowCache

    if any(type(c) is not KVCache for c in source):
        raise DeclinedError
    row = [
        DequantKVCache.from_kv(c) if kind == "int8" else QuantRowCache.from_kv(c, 4)
        for c in source
    ]
    return {"source": lambda: contents(source)}, {"row": row}


def quantized_join_q4(env, source):
    return quantized_join(env, source, kind="q4")


def int8_resume(env, standing):
    """A restored int8 cache prefills as bf16 (``to_bf16_cache``)."""
    from yunshu_engine.kernels import int8_kv

    if not all(
        int8_kv.is_int8_cache(c) and not hasattr(c, "kv_bits") for c in standing
    ):
        raise DeclinedError
    return {"source": lambda: contents(standing)}, {
        "row": [int8_kv.to_bf16_cache(c) for c in standing]
    }


def decode_slot(env, live):
    """The dense batch: a row's keys are copied into a slot, cut out when it leaves, and the slot goes to the next row."""
    from yunshu_engine.round_driver.batch import Slots

    if any(type(c) is not KVCache for c in live):
        raise DeclinedError
    slots = Slots(len(live))
    slots.reserve(N)
    slot = slots.alloc()
    for i, c in enumerate(live):
        slots.write_prefix(i, slot, c.keys, c.values, N)
    cut = []
    for i in range(len(live)):
        out = KVCache()
        out.keys, out.values = slots.read_prefix(i, slot, N)
        out.offset = N
        cut.append(out)
    slots.release(slot)
    slot = slots.alloc()
    for i in range(len(live)):
        slots.write_prefix(i, slot, cells.rows(N, 80), cells.rows(N, 81), N)
    mx.eval(*slots.arrays())
    return {"reply": lambda: contents(cut)}, {"row": live}


def own_row(env, caches):
    """The follow-up takes the finished row's cells as they are (``_own_row``): new cache objects over its arrays. Nobody
    else holds them, the row's own objects are dropped, so the follow-up is the only one that steps."""
    from yunshu_engine import batch_runner as br

    rows = br._own_row(caches)
    if rows is None:
        raise DeclinedError
    return {}, {"follow-up": rows}


HANDOVERS = {
    f.__name__: f
    for f in (
        store_clone, restore_clone, ssd_promotion, ram_lookup, ssd_lookup,
        deferred_capture, deferred_capture_head, deferred_store, deferred_store_over_budget, queued_write, inflight_serve, adoption, adoption_retracted,
        reference_snapshot, reference_end, reference_join, reference_quantized, standing_copy, standing_own, restore_point, merge_rows,
        warm_demotion, anchor_views, replay_block, quantized_join, quantized_join_q4, int8_resume, decode_slot, own_row,
    )
}  # fmt: skip

INT8 = {"int8", "int8-dequant"}
PLAIN = {"kv", "kv-spare"}
SPLIT = {"qsa-tail"}
NESTED = {"list-ring-kv", "list-ring-pool", "list-arrays-kv", "tuple-arrays-kv"}
HYBRID = {"hybrid", "hybrid-spare", "hybrid-qsa"}
REFERENCE = {*PLAIN, "arrays", "qsa", "qsa-spare", "hyv4-spare", *HYBRID}


def _only(*kinds) -> set[str]:
    return set(KINDS) - set(kinds)


# hand-over -> the kinds it refuses (it returns None / False, or never sees them). Pinned both ways: a function that starts
# refusing a class it handled, or starts handling one, changes this table.
# a composite is looked into: a ring inside it has no spare rows, as a flat ring has none
NO_ROOM = {
    "kv",
    "ring-wrapped",
    "list-ring-kv",
    "list-ring-pool",
    "qsa",
    *SPLIT,
    "deepseek-v41",
    "hybrid",
}
DECLINES: dict[str, set[str]] = {
    "ssd_lookup": INT8,
    "deferred_store_over_budget": INT8,
    "adoption": NO_ROOM,
    "adoption_retracted": NO_ROOM,
    "reference_snapshot": _only(*REFERENCE, *INT8),
    "reference_end": _only(*REFERENCE),
    "reference_join": _only(*REFERENCE),
    "reference_quantized": _only(*PLAIN),
    "standing_copy": _only("kv", "hybrid"),
    "standing_own": _only(*PLAIN, "hybrid", "hybrid-spare"),
    "restore_point": _only(*PLAIN, "arrays", "hybrid", "hybrid-spare"),
    "merge_rows": _only("arrays"),
    "warm_demotion": NESTED,
    "anchor_views": _only(*PLAIN, "qsa", "qsa-spare"),
    "replay_block": _only(*PLAIN, "arrays", "hybrid", "hybrid-spare"),
    "quantized_join": _only(*PLAIN),
    "quantized_join_q4": _only(*PLAIN),
    "int8_resume": _only(*INT8),
    "decode_slot": _only(*PLAIN),
    "own_row": _only(
        *PLAIN,
        "arrays",
        "qsa",
        "qsa-spare",
        *SPLIT,
        "hybrid",
        "hybrid-spare",
        "hybrid-qsa",
    ),
}

# Classes the SSD file format has no kind for: their checkpoints live in RAM only, a queued write of one leaves no file.
RAM_ONLY = INT8

# Known defects, each with its finding. Strict: the fix must delete the kinds it repairs.
M1 = "SPEC-67 M1: a row served from an in-flight write shares state lists and array objects with the writer and the next row"
M2 = "SPEC-67 M2: the SSD writer reads the very cells an adopted tip's row steps"
KNOWN_DEFECTS: list[tuple[str, set[str], str]] = []
KNOWN = {(h, k): why for h, kinds, why in KNOWN_DEFECTS for k in kinds}


def _case(handover: str, kind: str):
    why = KNOWN.get((handover, kind))
    marks = [pytest.mark.xfail(strict=True, reason=why)] if why else []
    return pytest.param(handover, kind, id=f"{handover}-{kind}", marks=marks)


@pytest.mark.parametrize(
    ("handover", "kind"), [_case(h, k) for h in HANDOVERS for k in KINDS]
)
def test_a_step_of_one_holder_changes_nobody_else(handover, kind, env):
    cache = make(kind)
    want = contents(cache)
    declined = kind in DECLINES.get(handover, set())
    try:
        frozen, stepping = HANDOVERS[handover](env, cache)
    except DeclinedError:
        assert declined, f"{handover} refused {kind}: it hands nothing over"
        return
    assert not declined, f"{handover} now takes {kind}: remove it from DECLINES"
    alone = {who: isolated(c) for who, c in stepping.items()}
    for i, (who, c) in enumerate(stepping.items()):
        decode(c, 100 * (i + 1))
        decode(alone[who], 100 * (i + 1))
    for who, c in stepping.items():
        assert contents(c) == contents(alone[who]), (
            f"{who} does not read what its own steps wrote"
        )
    for who, holder in frozen.items():
        read, expected = holder if isinstance(holder, tuple) else (holder, want)
        got = read()
        if who == "file" and kind in RAM_ONLY:
            assert got is None, f"the SSD tier now holds {kind}: drop it from RAM_ONLY"
            continue
        assert got is not None, f"{who} holds nothing"
        assert got == expected, f"{who} changed after another holder stepped"


# ---- completeness ----------------------------------------------------------------------------------------------------------------

ENGINE = Path(apm.__file__).parent
CELL_CALLS = {
    "clone_cache_entry", "_clone_prompt_cache_for_apc", "_alias_or_clone", "snapshot_prompt_cache_row",
    "single_native_arrays_row", "detach_for_writer", "from_state", "deepcopy", "own_cache", "_owned_cells",
}  # fmt: skip

# engine function that touches a holder's cells or copies one -> the hand-over above that steps it, or why it hands nothing over
READS = "reads sizes, lengths or metadata only"
DROPS = "drops or spills entries through the functions covered here"
CLASSIFIED: dict[str, str] = {
    "apc_manager:SpillDiskStore._write_chunked": "queued_write",
    "apc_manager:SpillDiskStore._write_payload_impl": "queued_write",
    "apc_manager:SpillDiskStore.write_now": "queued_write",
    "apc_manager:SpillDiskStore._enqueue_shard": "queued_write",
    "apc_manager:YunshuAPCManager._apply_inflight_serve": "inflight_serve",
    "apc_manager:YunshuAPCManager._covered_elsewhere": READS,
    "apc_manager:YunshuAPCManager._drain_unpersisted_locked": "ram_lookup",
    "apc_manager:YunshuAPCManager._drop_anchor": DROPS,
    "apc_manager:YunshuAPCManager._hand_off": "queued_write",
    "apc_manager:YunshuAPCManager._queue_before_adoption": "adoption",
    "apc_manager:SpillDiskStore._serve_capture": "inflight_serve",
    "apc_manager:_owned_cells": "queued_write",
    "apc_manager:own_cache": "queued_write",
    "apc_manager:_own_value": "queued_write",
    "apc_manager:_pinned_beyond_views": READS,
    "apc_manager:detach_for_writer": "queued_write",
    "apc_manager:YunshuAPCManager._promote_warm": "warm_demotion",
    "apc_manager:YunshuAPCManager._settle_warm": DROPS,
    "apc_manager:YunshuAPCManager._share_anchor_rows": "anchor_views",
    "apc_manager:YunshuAPCManager._skip_media_restore": READS,
    # tells the gain rule the shapes only (the size a deferred write saves)
    "apc_manager:YunshuAPCManager._persist_behind": READS,
    "apc_manager:YunshuAPCManager._spill": "queued_write",
    "apc_manager:YunshuAPCManager._spill_on_close": "queued_write",
    "apc_manager:YunshuAPCManager._try_adopt_exact_entry": "adoption",
    "apc_manager:YunshuAPCManager.admission_diagnostic": READS,
    "apc_manager:YunshuAPCManager.adoptable_protected_prefix": READS,
    "apc_manager:YunshuAPCManager._count_locked": READS,
    "apc_manager:YunshuAPCManager.anchor_bytes": READS,
    "apc_manager:YunshuAPCManager.cache_overview": READS,
    "apc_manager:YunshuAPCManager.console_snapshot": READS,
    "apc_manager:YunshuAPCManager.probe_exact_length": READS,
    # SPEC-130: one pass of the same question, so a refusal walks the list. It reads each entry's
    # prompt_cache only to ask whether its K/V is cuttable — no cell is copied or handed over.
    "apc_manager:YunshuAPCManager.probe_exact_snapshot": READS,
    "apc_manager:YunshuAPCManager.shed_ram": DROPS,
    "apc_manager:YunshuAPCManager.stored_donor": "anchor_views",
    "apc_manager:_Coordinator.merge_rows": "merge_rows",
    "apc_manager:_Coordinator.store_checkpoint": "deferred_store",
    "apc_manager:_Coordinator.store_decode_tail": "standing_copy",
    "apc_manager:_alias_or_clone._fallback": "deferred_capture_head",
    "apc_manager:prefix_cache_refusal": "probes a fresh cache at load, nobody else holds it",
    "apc_reference:deep_copy_metadata": "no engine caller: a shallow copy, wrong for a second consumer that steps",
    "apc_warm:WarmTier._decode": "warm_demotion",
    "apc_warm:WarmTier.demote": "warm_demotion",
    "batch_runner:BatchRunner._store_decode_cache": "standing_own",
    "batch_runner:_standing_copy": "standing_copy",
    "batch_runner:_own_row": "own_row",
    "driver:RoundDriver._can_snapshot": "probes whether a clone exists and drops it",
    "driver:RoundDriver._inline_caches": "deferred_capture_head",
    "driver:RoundDriver._capture_point": "reference_end",
    "driver:RoundDriver._restore_point": "restore_point",
    "driver:RoundDriver._sample": "keeps the mirostat numbers from before a draw; no cache cell",
    "driver:RoundDriver._snapshot_tap.tap": "deferred_capture_head",
}


def _cell_functions() -> set[str]:
    """Functions of the prefix cache, the runner and the round driver that touch ``.prompt_cache`` or a cell-copying call."""
    found = set()

    def visit(node, path, qual):
        for ch in ast.iter_child_nodes(node):
            if not isinstance(
                ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                visit(ch, path, qual)
                continue
            name = [*qual, ch.name]
            if not isinstance(ch, ast.ClassDef) and _touches_cells(ch):
                found.add(f"{path.stem}:{'.'.join(name)}")
            visit(ch, path, name)

    files = [
        *ENGINE.glob("apc*.py"),
        ENGINE / "batch_runner.py",
        *(ENGINE / "round_driver").glob("*.py"),
    ]
    for f in files:
        visit(ast.parse(f.read_text()), f, [])
    return found


def _touches_cells(fn) -> bool:
    todo = list(ast.iter_child_nodes(fn))
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(n, ast.Attribute) and n.attr == "prompt_cache":
            return True
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            owner = getattr(getattr(f, "value", None), "id", "")
            if name in CELL_CALLS or (name == "copy" and owner == "copy"):
                return True
        todo += ast.iter_child_nodes(n)
    return False


def test_every_function_that_touches_cells_is_classified():
    found = _cell_functions()
    new = sorted(found - set(CLASSIFIED))
    assert not new, f"cover these in HANDOVERS or say why they hand nothing over: {new}"
    gone = sorted(set(CLASSIFIED) - found)
    assert not gone, f"no longer in the engine, drop them: {gone}"
    named = {v for v in CLASSIFIED.values() if " " not in v}
    assert named <= set(HANDOVERS), named - set(HANDOVERS)


def test_the_check_sees_a_shared_state_list():
    """The control: a shallow copy (what SPEC-67 served) must be caught for a recurrent, a ring and a spare K/V cell."""
    import copy

    for kind in ("arrays", "ring-wrapped", "kv-spare"):
        source = make(kind)
        a, b = [[copy.copy(c) for c in source] for _ in range(2)]
        alone = isolated(a)
        decode(a, 100)
        decode(alone, 100)
        decode(b, 200)
        assert contents(a) != contents(alone), kind
