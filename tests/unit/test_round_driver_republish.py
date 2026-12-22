"""The republish paths move the row's buffers as they are: no whole-buffer zeroing (SPEC-64 —
the zeroed tail past the checkpoint is never read, every serialize path slices keys[..., :offset, :];
zeroing it materialised the whole K/V buffer at every release, the SPEC-58b class). Pinned here:
the tail keeps its decoded values, the buffers are moved (not copied), offset is the checkpoint's.
The one exception (OPTION A, SPEC-67): the END-mode reference is padded to the checkpoint length +
REFERENCE_HEADROOM_TOKENS at publish — the row is finishing and the adoption guard needs the
capacity for the conversation's next turn; the pad is new zero rows BEYOND the buffer, so the
no-zeroing invariant stands."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import KVCache  # noqa: E402

from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402

N = 32
PREFIX = 24


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _cache():
    """A KVCache whose 32 rows are written: K = 5.0, V = 7.0, offset = N."""
    kv = KVCache()
    kv.update_and_fetch(
        mx.full((1, 1, N, 4), 5.0, mx.bfloat16), mx.full((1, 1, N, 4), 7.0, mx.bfloat16)
    )
    return kv


class _FakeAPC:
    def __init__(self):
        self.deferred = []
        self.restored = []
        self.flushed = 0
        self.manager = SimpleNamespace(holds_exact=lambda ids, salt: False)

    def defer_reference_checkpoint(self, ids, entries, *, extra_hash=0):
        self.deferred.append((tuple(ids), entries, extra_hash))
        return True

    def flush_deferred_checkpoints(self):
        self.flushed += 1

    def republish_restore_point(self, ids, entries, *, extra_hash=0):
        self.restored.append((tuple(ids), entries, extra_hash))
        return True


def _row(apc, point_attr, point):
    attrs = {
        point_attr: point,
        "apc": apc,
        "req": SimpleNamespace(ids=list(range(N))),
        "salt": 7,
    }
    return SimpleNamespace(**attrs)


def test_republish_reference_moves_the_buffers_and_leaves_the_tail_unzeroed():
    """OPTION A (SPEC-67): the end-mode reference is the one place the reference path copies —
    the K/V is padded to logical + REFERENCE_HEADROOM_TOKENS so the adoption guard (capacity >=
    the next prompt) passes (replay-b3: 13/13 verdicts "capacity < prompt", 0 adoptions — the
    decode commits trim the capacity to the logical length). The SPEC-58b invariant stands:
    nothing is zeroed over the row's data — the tail past the checkpoint keeps its written
    values, and the pad is new rows BEYOND the buffer (never read: serialize slices :offset)."""
    from yunshu_engine.round_driver.driver import REFERENCE_HEADROOM_TOKENS

    apc = _FakeAPC()
    kv = _cache()
    keys = kv.keys
    capacity = int(
        keys.shape[-2]
    )  # update_and_fetch pads the buffer to its step boundary
    row = _row(apc, "reference_point", (PREFIX, [{}], [], [], "end"))
    RoundDriver._republish_reference(None, row, [kv])
    assert apc.flushed == 1
    ids, entries, extra_hash = apc.deferred[0]
    assert ids == tuple(range(PREFIX)) and extra_hash == 7
    entry = entries[0]
    assert entry.offset == PREFIX
    # Option A: the end-mode publish pads — a copy carrying the next-turn headroom
    assert entry.keys is not keys
    assert tuple(entry.keys.shape) == (1, 1, PREFIX + REFERENCE_HEADROOM_TOKENS, 4)
    assert tuple(entry.values.shape) == (1, 1, PREFIX + REFERENCE_HEADROOM_TOKENS, 4)
    assert kv.keys is None and kv.values is None  # the row's cache gave them up
    # the tail past the checkpoint (rows [PREFIX, N): what the old zeroing wiped) keeps its
    # written values: zeroing it was the stall, and nothing reads it (serialize slices :offset)
    assert float(mx.mean(entry.keys[..., PREFIX:N, :])) == pytest.approx(5.0)
    assert float(mx.mean(entry.values[..., PREFIX:N, :])) == pytest.approx(7.0)
    # the pad is new rows BEYOND the buffer: zeros, never read
    assert float(mx.mean(entry.keys[..., capacity:, :])) == 0.0


def test_republish_restore_moves_the_buffers_and_leaves_the_tail_unzeroed():
    apc = _FakeAPC()
    kv = _cache()
    keys = kv.keys
    row = _row(apc, "restore_point", (PREFIX, [None]))
    RoundDriver._republish_restore(None, row, [kv])
    assert apc.restored, "the restore point was not stored"
    ids, entries, extra_hash = apc.restored[0]
    assert ids == tuple(range(PREFIX)) and extra_hash == 7
    entry = entries[0]
    assert entry.offset == PREFIX
    assert entry.keys is keys  # moved, not copied
    assert float(mx.mean(entry.keys[..., PREFIX:N, :])) == pytest.approx(5.0)
    assert float(mx.mean(entry.values[..., PREFIX:N, :])) == pytest.approx(7.0)


def test_a_held_reference_entry_is_not_republished():
    apc = _FakeAPC()
    apc.manager.holds_exact = lambda ids, salt: True
    kv = _cache()
    row = _row(apc, "reference_point", (PREFIX, [{}], [], [], "end"))
    RoundDriver._republish_reference(None, row, [kv])
    assert apc.deferred == [] and apc.flushed == 0


def test_the_serialized_checkpoint_is_byte_identical_with_and_without_the_zeroing(
    tmp_path,
):
    """SPEC-64 class 2's claim, pinned at the file level: the disk path serializes
    keys[..., :offset, :], so a checkpoint stored from the row's kept tail and one stored
    from the old zeroed tail are the same bytes — on the plain KVCache branch and on
    Qwen4's QSAKVCache (the snapshot/state branch)."""
    from mlx_vlm.apc import DiskBlockStore

    qsa = pytest.importorskip("mlx_vlm.models.qwen4_exp.language").QSAKVCache

    def entry(zero_tail: bool, cls):
        c = cls()
        c.update_and_fetch(
            mx.full((1, 1, N, 4), 5.0, mx.bfloat16),
            mx.full((1, 1, N, 4), 7.0, mx.bfloat16),
        )
        if zero_tail:
            c.keys[..., PREFIX:, :] = 0
            c.values[..., PREFIX:, :] = 0
        c.offset = PREFIX
        return c

    def serialized(c, filename):
        arrays, metadata = {}, {}
        assert DiskBlockStore._snapshot_exact_cache_entry(
            None, c, "c0", arrays, metadata
        )
        path = tmp_path / filename
        mx.save_safetensors(str(path), arrays)
        return path.read_bytes(), metadata

    for cls in (KVCache, qsa):
        zeroed, meta_z = serialized(
            entry(True, cls), f"{cls.__name__}_zeroed.safetensors"
        )
        kept, meta_k = serialized(entry(False, cls), f"{cls.__name__}_kept.safetensors")
        assert meta_z == meta_k
        assert zeroed == kept, (
            f"{cls.__name__}: the stored bytes differ with the zeroing"
        )
