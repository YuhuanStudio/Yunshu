"""The first long lookup after a restart must not read and parse every stored checkpoint on the MLX thread (12-21 02:44: 2.4 s stall)."""

import threading

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from tests.unit.test_apc_disk_hardening import BLOCK, _put, _store  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore, _tokens_from_header  # noqa: E402


def test_header_token_parse_equals_the_per_item_parse():
    text = ",".join(str(x) for x in (1, 7, 151_935, 0, 42))
    old = np.fromiter((int(x) for x in text.split(",") if x), dtype=np.int32)
    got = _tokens_from_header(text)
    assert got.dtype == np.int32 and np.array_equal(got, old)
    assert _tokens_from_header("").shape == (0,)
    big = np.random.default_rng(1).integers(0, 262_144, 100_000, dtype=np.int32)
    assert np.array_equal(_tokens_from_header(",".join(map(str, big.tolist()))), big)


def _populate(tmp_path, n=4):
    store = _store(tmp_path)
    keys = []
    for i in range(n):
        toks = tuple(range(1 + i, 33 + 16 * i))
        keys.append(_put(store, toks))
    return keys


def test_warm_up_parses_every_entry_off_the_lookup_path(tmp_path, monkeypatch):
    keys = _populate(tmp_path)
    fresh = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)  # a restart
    assert not fresh.__dict__.get("_exact_meta_by_hash")
    t = fresh.warm_exact_meta()
    assert isinstance(t, threading.Thread) and t.daemon
    t.join(20)
    metas = fresh._exact_meta_by_hash
    assert {k for k in keys if k in metas} == set(keys)
    # the lookup now only compares tokens: parsing a file again would fail the test
    monkeypatch.setattr(
        fresh,
        "_open_shard_header",
        lambda p: pytest.fail("parsed a header on the lookup path"),
    )
    prompt = tuple(range(1 + 3, 33 + 16 * 3)) + (9999,)
    hit = fresh.find_exact_prefix(prompt, extra_hash=0, block_size=BLOCK)
    assert hit is not None and hit[1] == len(prompt) - 1


def test_a_lookup_during_the_warm_up_gets_the_same_answer_and_parses_once(
    tmp_path, monkeypatch
):
    keys = _populate(tmp_path)
    fresh = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    calls = []
    real = fresh._open_shard_header

    def counting(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(fresh, "_open_shard_header", counting)
    prompt = tuple(range(1 + 2, 33 + 16 * 2)) + (9999,)
    t = fresh.warm_exact_meta()
    hit = fresh.find_exact_prefix(prompt, extra_hash=0, block_size=BLOCK)
    t.join(20)
    ref = SpillDiskStore(tmp_path, namespace="ns", num_workers=1).find_exact_prefix(
        prompt, extra_hash=0, block_size=BLOCK
    )
    assert hit == ref and hit is not None
    assert len(calls) == len(set(calls)) == len(keys)  # each file parsed exactly once
