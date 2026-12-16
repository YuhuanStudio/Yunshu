"""MoE expert SSD streaming: a resident set of experts per layer, the rest read from the safetensors on demand.

One shared capability for every family whose routed experts are an mlx-lm ``SwitchGLU`` (``switch_mlp``): the stacked
``[E, ...]`` expert tensors of a layer are replaced by an *arena* of ``S`` slots with the same layout. A call
``switch_mlp(x, inds)`` first learns the routed experts on the host (one sync per layer), reads the missing ones
from the checkpoint's own files into free slots, and then runs the unchanged ``SwitchGLU`` on ``slot_of[inds]``.
A ``(token, k)`` pair's output depends only on that expert's bytes and the row, never on the arena size or the
other rows, so the outputs equal the fully resident ones bit for bit. A call that routes to more distinct experts
than the arena holds runs in groups and merges the per-pair outputs before the (unchanged) weighted sum.

Design and measurements: docs/research/estream/DESIGN.md (private).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import struct
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import greenlet
import mlx.core as mx
import numpy as np

from . import expert_policy

logger = logging.getLogger(__name__)

_PROJS = ("gate_proj", "up_proj", "down_proj")
_KINDS = ("weight", "scales", "biases")
_NAME = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:.*\.)?switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)
_DTYPES = {
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "U32": mx.uint32,
    "U8": mx.uint8,
    "I32": mx.int32,
}
MIN_RESIDENT = 0.10  # smallest resident share the automatic choice picks


# Subtrees whose experts stay in memory: draft heads and the speech decoders of an omni checkpoint (a Talker has its own routed
# experts under the same layer numbers as the Thinker, so file keys and module names would collide).
RESIDENT_PARTS = frozenset({"talker", "code_predictor"})


def streams_name(name: str) -> bool:
    """False for a tensor or module path inside a subtree that is never streamed (RESIDENT_PARTS)."""
    return "mtp" not in name and RESIDENT_PARTS.isdisjoint(name.split("."))


def _expert_key(name: str) -> tuple[int, str, str] | None:
    """(layer, projection, kind) of a routed-expert tensor that streaming serves; None for anything else
    (draft-head experts and every non-expert tensor stay in the checkpoint's shards)."""
    m = _NAME.search(name)
    if m is None or not streams_name(name):
        return None
    return int(m.group(1)), m.group(2), m.group(3)


class StreamError(RuntimeError):
    """A read or layout problem. Streaming never falls back to wrong weights: it raises."""


class Slice:
    """Where one stacked expert tensor lives: expert ``e`` is ``nbytes`` bytes at ``offset + e * nbytes``."""

    __slots__ = ("path", "offset", "nbytes", "shape", "dtype")

    def __init__(
        self, path: str, offset: int, nbytes: int, shape: tuple, dtype: Any
    ) -> None:
        self.path, self.offset, self.nbytes, self.shape, self.dtype = (
            path,
            offset,
            nbytes,
            shape,
            dtype,
        )


class ExpertFiles:
    """Layout of the routed-expert tensors of a checkpoint, from its safetensors headers (no tensor data read)."""

    def __init__(self, model_dir: str | Path) -> None:
        self.dir = Path(model_dir)
        self._eio: dict[str, int] = {}
        self._size: dict[str, int] = {}
        self.layers: dict[int, dict[tuple[str, str], Slice]] = {}
        self.num_experts: dict[int, int] = {}
        index = self.dir / "model.safetensors.index.json"
        if index.exists():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            files = [p.name for p in sorted(self.dir.glob("*.safetensors"))]
        for fn in files:
            self._scan(str(self.dir / fn))
        if not self.layers:
            raise StreamError(f"no routed-expert tensors (switch_mlp.*) in {self.dir}")

    def _scan(self, path: str) -> None:
        try:
            with open(path, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                if n > 200_000_000:
                    raise ValueError("implausible safetensors header")
                fh.seek(0, 2)
                if 8 + n > fh.tell():
                    raise ValueError("safetensors header runs past the end of the file")
                fh.seek(8)
                header = json.loads(fh.read(n))
            if not isinstance(header, dict):
                raise ValueError("safetensors header is not a dict")
        except (OSError, ValueError, struct.error):
            # a bad shard contributes nothing and the scan continues with the rest (omlx
            # 52252850 skips a shard whose header will not read); if every shard is bad,
            # __init__ still raises StreamError.
            return
        base = 8 + n
        for name, ent in header.items():
            if name == "__metadata__":
                continue
            key = _expert_key(name)
            if key is None:
                continue
            lid, proj, kind = key
            lo, hi = ent["data_offsets"]
            shape = tuple(ent["shape"])
            experts = shape[0]
            if (hi - lo) % experts:
                raise StreamError(
                    f"{name}: {hi - lo} bytes do not split into {experts} experts"
                )
            self.num_experts[lid] = experts
            self.layers.setdefault(lid, {})[(proj, kind)] = Slice(
                path, base + lo, (hi - lo) // experts, shape[1:], _DTYPES[ent["dtype"]]
            )

    def expert_bytes(self, layer: int) -> int:
        return sum(s.nbytes for s in self.layers[layer].values())

    @staticmethod
    def require() -> None:
        """The one reader is Metal fast resource loading: there is no fallback, so a machine without it fails at load."""
        from . import estream_io

        if not estream_io.available():
            raise StreamError(
                "expert streaming needs Metal fast resource loading (MTLIOCommandQueue), not available on this machine"
            )

    def read_into(
        self, layer: int, experts: list[int], dests: dict[tuple[str, str], list[int]]
    ) -> int:
        """Read ``experts`` of one layer straight into memory at ``dests[(proj, kind)][i]`` (the address where expert ``i``'s
        tensor goes): every tensor of every expert in one batch of Metal IO loads, no host buffer, no ``mx.array`` copy.
        The addresses are slots of an evaluated MLX array (unified memory); the caller guarantees nothing computes on those
        slots meanwhile. A failed or short load raises. Returns the bytes read."""
        from . import estream_io

        total = 0
        hs, offs, sizes, ptrs = [], [], [], []
        for key, sl in self.layers[layer].items():
            h = self._eio.get(sl.path)
            if h is None:
                self.require()
                h = self._eio[sl.path] = estream_io.open_file(sl.path)
                self._size[sl.path] = os.path.getsize(sl.path)
            for i, e in enumerate(experts):
                if (
                    sl.offset + (e + 1) * sl.nbytes > self._size[sl.path]
                ):  # Metal IO does not report a read past the end
                    raise StreamError(
                        f"{sl.path}: expert {e} lies past the end of the file (truncated checkpoint?)"
                    )
                hs.append(h)
                offs.append(sl.offset + e * sl.nbytes)
                sizes.append(sl.nbytes)
                ptrs.append(dests[key][i])
            total += len(experts) * sl.nbytes
        estream_io.read(hs, offs, sizes, ptrs)
        return total

    def read_rows(
        self, layer: int, experts: list[int]
    ) -> dict[tuple[str, str], mx.array]:
        """The tensors of ``experts`` of one layer as fresh evaluated arrays ``[n, ...]`` (loaded in place by Metal IO)."""
        rows = {
            k: mx.zeros((len(experts), *sl.shape), dtype=sl.dtype)
            for k, sl in self.layers[layer].items()
        }
        mx.eval(list(rows.values()))
        addr = _arena_addresses(rows)
        self.read_into(
            layer,
            experts,
            {
                k: [
                    addr[k] + i * self.layers[layer][k].nbytes
                    for i in range(len(experts))
                ]
                for k in rows
            },
        )
        return rows

    def close(self) -> None:
        from . import estream_io

        for h in self._eio.values():
            estream_io.close_file(h)
        self._eio.clear()
        self._size.clear()


def _moe_config(model_dir: str | Path) -> dict:
    """The routing fields of the checkpoint's config.json (top-level or ``text_config``); {} when absent."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    return {**cfg, **(cfg.get("text_config") or {})}


def kept_sizes(model_dir: str | Path, prune: float) -> dict[int, int] | None:
    """Experts each layer keeps at pruning coverage ``prune`` (``attach(prune=)``), from the checkpoint's routing profile;
    None without a profile (or prune off). Same floor (the router's top-k) and the same hash-layer exception (config ``num_hash_layers``) as ``attach``."""
    if not prune > 0.0:
        return None
    from . import paths

    profile = expert_policy.load_profile(model_dir, paths.home())
    if profile is None:
        return None
    cfg = _moe_config(model_dir)
    top_k, hashed = (
        int(cfg.get("num_experts_per_tok") or 1),
        int(cfg.get("num_hash_layers") or 0),
    )
    files = ExpertFiles(model_dir)
    try:
        return {
            lid: len(expert_policy.prune_keep(profile[lid], prune, top_k))
            if lid in profile and lid >= hashed
            else e
            for lid, e in files.num_experts.items()
        }
    finally:
        files.close()


def _left_on_disk(model_dir: str | Path, resident: float, prune: float) -> int:
    """Bytes of routed experts not held in arenas at ``resident`` (a share of the kept experts) and ``prune``."""
    kept = kept_sizes(model_dir, prune)
    if not 0.0 < resident < 1.0 and kept is None:
        return 0
    files = ExpertFiles(model_dir)
    try:
        total = 0
        for lid, e in files.num_experts.items():
            eff = kept[lid] if kept is not None else e
            slots = max(1, int(round(resident * eff))) if resident < 1.0 else eff
            total += (e - min(slots, eff)) * files.expert_bytes(lid)
        return total
    finally:
        files.close()


def weights_delta(model_dir: str | Path, resident: float, prune: float = 0.0) -> int:
    """Bytes to add to the on-disk size of the shards to get the weight memory at ``resident`` (a fraction of each
    layer's experts, of the kept experts when ``prune`` is on): minus the experts left on disk."""
    return -_left_on_disk(model_dir, resident, prune)


def streamed_bytes(model_dir: str | Path, resident: float, prune: float = 0.0) -> int:
    """Bytes of routed experts that stay on disk at ``resident`` (a fraction of each layer's experts): what admission
    must not count as loaded weights."""
    return _left_on_disk(model_dir, resident, prune)


def experts_total(model_dir: str | Path) -> int:
    """Bytes of the routed experts of a checkpoint (0 when it has no stackable experts)."""
    try:
        files = ExpertFiles(model_dir)
    except StreamError:
        return 0
    try:
        return sum(e * files.expert_bytes(lid) for lid, e in files.num_experts.items())
    finally:
        files.close()


def layer_expert_bytes(model_dir: str | Path) -> int:
    """Bytes of the routed experts of the largest layer (0 when the checkpoint has no stackable experts): the host read
    buffer of one layer's misses is at most this."""
    try:
        files = ExpertFiles(model_dir)
    except StreamError:
        return 0
    try:
        return max(
            (e * files.expert_bytes(lid) for lid, e in files.num_experts.items()),
            default=0,
        )
    finally:
        files.close()


def _arena_addresses(arrays: dict) -> dict[tuple[str, str], int]:
    """Storage address of each evaluated arena array (MLX arrays live in unified memory). The bytes are exposed as uint8 because
    the buffer protocol has no bfloat16; a write through the address is checked to land in the array itself, else it fails
    loudly (a copy would be written, not the arena)."""
    out = {}
    for key, arr in arrays.items():
        raw = arr.view(mx.uint8)
        mx.eval(raw)
        view = np.asarray(memoryview(raw))
        if (
            view.base is None
            or not view.flags.writeable
            or view.size != int(np.prod(arr.shape)) * arr.dtype.size
        ):
            raise StreamError(
                f"arena tensor {key} is not addressable in place; this reader cannot load into it"
            )
        view.reshape(-1)[0] = 0x5A
        seen = np.array(arr.reshape(-1)[:1].view(mx.uint8))[0]
        view.reshape(-1)[0] = 0
        if int(seen) != 0x5A:
            raise StreamError(
                f"arena tensor {key}: the address does not alias the array storage"
            )
        out[key] = int(view.__array_interface__["data"][0])
    return out


def _lru_victims(
    slot_of: OrderedDict[int, int], pin: set[int], count: int
) -> list[int]:
    """The ``count`` least recently used experts that are not pinned, in LRU order (one pass over the arena)."""
    out: list[int] = []
    if count <= 0:
        return out
    for v in slot_of:
        if v not in pin:
            out.append(v)
            if len(out) == count:
                return out
    raise StreamError(
        f"{count} experts to load but only {len(out)} unpinned slots to evict"
    )


class LayerArena:
    """``slots`` expert slots of one layer plus the expert -> slot table and an LRU order."""

    def __init__(
        self,
        files: ExpertFiles,
        layer: int,
        slots: int,
        switch: Any,
        keep: list[int] | None = None,
    ) -> None:
        self.files, self.layer = files, layer
        self.num_experts = files.num_experts[layer]
        # pruned layer (lossy option): the router can only pick these experts, the rest are never loaded
        self.keep = keep
        self._kept = frozenset(keep) if keep is not None else frozenset()
        # mode "alias": device table expert -> the kept expert that stands in for it (None: the router never picks a dropped one)
        self.alias: mx.array | None = None
        # mode skip: 1.0 for a kept expert, 0.0 for a dropped one (its pick adds nothing)
        self.skip: mx.array | None = None
        self.eligible = len(keep) if keep is not None else self.num_experts
        self.slots = max(1, min(slots, self.eligible))
        self.slot_of: OrderedDict[int, int] = OrderedDict()  # expert -> slot, LRU first
        self.free = list(range(self.slots))
        self.arrays: dict[tuple[str, str], mx.array] = {}
        for (proj, kind), sl in files.layers[layer].items():
            mod = getattr(switch, proj)
            cur = getattr(mod, kind)
            if (
                tuple(cur.shape) != (self.num_experts, *sl.shape)
                or cur.dtype != sl.dtype
            ):
                raise StreamError(
                    f"layer {layer} {proj}.{kind}: model has {tuple(cur.shape)} {cur.dtype}, "
                    f"file has {(self.num_experts, *sl.shape)} {sl.dtype}"
                )
            arr = mx.zeros((self.slots, *sl.shape), dtype=sl.dtype)
            setattr(mod, kind, arr)
            self.arrays[(proj, kind)] = arr
        mx.eval(list(self.arrays.values()))
        self._slot_bytes = {
            key: int(np.prod(arr.shape[1:])) * arr.dtype.size
            for key, arr in self.arrays.items()
        }
        self._addr = _arena_addresses(
            self.arrays
        )  # storage address of each arena tensor: misses load straight into the slots
        self.hits = self.misses = self.evictions = 0
        self.bytes_read = 0
        # expert_policy.OnlineProfile shared by the model's arenas (set by attach)
        self.online: Any = None
        self.autosave: Callable[[], None] | None = None
        self.count = np.zeros(
            self.num_experts
        )  # how often each expert was routed to (the routing profile of this session)
        # optional callable(layer, host picks [rows, k]): routing traces for offline replay
        self.recorder: Any = None
        # optional callable(layer, picks, expert outputs [.., k, D]): REAP calibration (bigmoe_calibrate.py)
        self.saliency: Any = None
        self.map = mx.zeros(
            (self.num_experts,), dtype=mx.int32
        )  # expert -> slot on the device (valid for resident experts)
        self.warm = False
        self.pending: list[
            mx.array
        ] = []  # lazy results that still read this arena's slots (see reads / settle)
        self.unregistered = (
            False  # a chunk was yielded and its result not registered yet (see chunks)
        )
        # probe mode: calls run on the arena's current bytes, no routing sync and no reads (see dry_run)
        self.dry = False
        self.t = {
            "sync": 0.0,
            "read": 0.0,
            "calls": 0,
            "miss_calls": 0,
            "overlap": 0,
            # Decode only (a call of at most 16 rows): where one layer's time goes. ``dec_sync`` waits for the GPU to hand
            # the router's picks to the host, ``dec_post`` is the host work after it (reads, slot ids, the expert call's
            # graph), ``dec_gap`` is the host time between two layers' calls (the next layer's attention graph).
            "dec_calls": 0,
            "dec_sync": 0.0,
            "dec_post": 0.0,
            "dec_gap": 0.0,
        }

    def reset_stats(self) -> None:
        """Count from here: the loads that fill an arena before serving (seed, fill_all) are not traffic."""
        self.hits = self.misses = self.evictions = 0
        self.bytes_read = 0
        self.t["read"] = 0.0
        self.t["miss_calls"] = 0

    def reads(self, *results: mx.array) -> None:
        """Register lazy ``results`` that read this arena's slots. A miss loads its experts in place over slots, outside
        MLX's graph, so before any load the arena evaluates what is registered (``settle``). A big result is evaluated at
        once instead of being held, so the registry never retains more than ``PENDING_BYTES`` per layer."""
        self.unregistered = False
        for r in results:
            if r.size * r.dtype.size > PENDING_BYTES:
                mx.eval(r)
            else:
                self.pending.append(r)

    def settle(self) -> None:
        """Evaluate every registered reader: after this no unevaluated result reads a slot, so a load may overwrite one."""
        if self.pending:
            mx.eval(self.pending)
            self.pending.clear()

    def ensure(self, wanted: list[int]) -> dict[int, int]:
        """Slots of ``wanted`` (distinct experts, at most ``self.slots``), reading the missing ones."""
        if len(wanted) > self.slots:
            raise StreamError("more experts than slots in one group")
        pin = set(wanted)
        if self.keep is not None and not pin <= self._kept:
            raise StreamError(
                f"layer {self.layer}: routed to pruned experts {sorted(pin - self._kept)} (they have no weights loaded)"
            )
        self.count[wanted] += 1
        missing = [e for e in wanted if e not in self.slot_of]
        for e in wanted:
            if e in self.slot_of:
                self.slot_of.move_to_end(e)
        self.hits += len(wanted) - len(missing)
        if not missing:
            return {e: self.slot_of[e] for e in wanted}
        self.misses += len(missing)
        # Plan the slots on copies: the mapping changes only after the read and the write have succeeded.
        free = list(self.free)
        targets: list[int] = []
        for _ in range(min(len(free), len(missing))):
            targets.append(free.pop())
        victims = _lru_victims(self.slot_of, pin, len(missing) - len(targets))
        targets += [self.slot_of[v] for v in victims]
        if self.unregistered:
            raise StreamError(
                f"layer {self.layer}: a chunk's result was not registered with arena.reads() before the next load"
            )
        t0 = time.perf_counter()
        # a lazy result built from the previous call may still read the slots about to be overwritten
        self.settle()
        dests = {
            k: [self._addr[k] + s * self._slot_bytes[k] for s in targets]
            for k in self.arrays
        }
        try:
            nread = self.files.read_into(
                self.layer, missing, dests
            )  # a failed load raises before anything is published
        except BaseException:
            # A failed load may have half-filled the evicted slots: their experts are unmapped, nothing is published.
            for v in victims:
                self.free.append(self.slot_of.pop(v))
            raise
        self.t["read"] += time.perf_counter() - t0
        self.t["miss_calls"] += 1
        for v in victims:
            del self.slot_of[v]
        self.evictions += len(victims)
        self.free = free
        for e, s in zip(missing, targets, strict=False):
            self.slot_of[e] = s
        self.map[mx.array(np.asarray(missing, dtype=np.int32))] = mx.array(
            np.asarray(targets, dtype=np.int32)
        )
        self.warm = len(self.slot_of) == self.eligible
        self.bytes_read += nread
        if self.autosave is not None:
            self.autosave()
        return {e: self.slot_of[e] for e in wanted}

    def chunks(self, picks: mx.array):
        """For a fused kernel that routes on the device: yield row ranges ``(lo, hi)`` of ``picks`` [R, k] whose experts
        fit the arena, each with its experts already resident (the expert -> slot ``self.map`` is valid for them).
        One range when everything fits (always, once the arena is full); a range ends where the next row would
        push the distinct experts past the slots. Rows are independent in the kernels, so chunking never changes a row.
        Misses load in place, so the consumer must pass each chunk's lazy result to ``reads`` before advancing (the next
        chunk's load may overwrite slots that result still reads); advancing without it raises."""
        if self.warm or self.dry:
            yield 0, int(picks.shape[0])
            return
        mx.eval(picks)
        host = np.asarray(picks)
        if self.recorder is not None:
            self.recorder(self.layer, host)
        lo = 0
        cur: set[int] = set()
        try:
            for r in range(host.shape[0]):
                row = {int(e) for e in host[r]}
                if len(row) > self.slots:
                    raise StreamError(
                        f"layer {self.layer}: {len(row)} experts for one row, arena has {self.slots} slots"
                    )
                if len(cur | row) > self.slots:
                    self.ensure(sorted(cur))
                    self.unregistered = True
                    yield lo, r
                    lo, cur = r, set()
                cur |= row
            self.ensure(sorted(cur))
            self.unregistered = True
            yield lo, host.shape[0]
        except BaseException:
            self.unregistered = (
                False  # the call is being abandoned: nothing is left to protect
            )
            raise

    def stack(self, distinct: list[int]) -> dict[tuple[str, str], mx.array]:
        """The layer's stacked ``[E, ...]`` expert tensors for a call that routes to ``distinct``: the resident experts'
        rows gathered from the arena, the others read from the checkpoint (the rows no one routes to hold stale bytes
        and are never read). The arena itself is not changed."""
        missing = [e for e in distinct if e not in self.slot_of]
        data = self.files.read_rows(self.layer, missing) if missing else {}
        self.hits += len(distinct) - len(missing)
        self.misses += len(missing)
        self.bytes_read += sum(int(b.nbytes) for b in data.values())
        miss_idx = mx.array(np.asarray(missing, dtype=np.int32)) if missing else None
        out = {}
        for (proj, kind), arr in self.arrays.items():
            full = mx.take(
                arr, self.map, axis=0
            )  # resident experts' rows are valid, the others are overwritten
            if missing:
                full[miss_idx] = data[(proj, kind)]
            out[(proj, kind)] = full
        return out

    def seed(self, counts: np.ndarray) -> None:
        """Load the experts the routing profile says are used most, most used first, until the slots are full."""
        order = expert_policy.seed_order(counts)[: self.slots]
        for i in range(0, len(order), 32):
            self.ensure(order[i : i + 32])
            mx.eval(list(self.arrays.values()))
        self.count[:] = 0  # the seed is not traffic
        self.reset_stats()

    def fill_all(self, batch: int = 32) -> None:
        """Load every expert (every kept expert of a pruned layer; a full arena): afterwards ``warm`` holds and calls never sync with the host."""
        every = self.keep if self.keep is not None else list(range(self.num_experts))
        for i in range(0, len(every), batch):
            self.ensure(every[i : i + batch])
            mx.eval(
                list(self.arrays.values())
            )  # materialise per batch: no pile of pending writes holding every row
        self.reset_stats()


# perf_counter at the end of the last decode layer call (the gap to the next one is host graph building)
_LAST_EXIT = [0.0]
_GAP_MAX_S = 0.05


class StreamedSwitch:
    """Drop-in for a ``SwitchGLU``: same call, experts served from a ``LayerArena``."""

    def __init__(self, inner: Any, arena: LayerArena) -> None:
        self.inner: Callable[..., mx.array] = inner
        self.arena = arena

    # No attribute delegation on purpose: code that finds ``up_proj`` / ``gate_proj`` / ``down_proj`` on a switch
    # (the speculative verifier's own expert call, the fused gather kernels) would run them on the arena with
    # expert ids instead of slot ids. Without them those callers take the plain ``switch_mlp(x, inds)`` call.

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """The resident ``SwitchGLU`` call. When the step's experts fit the arena it runs on slot ids; when they do
        not (a large prefill chunk) it runs on this layer's experts staged for the step (``_staged``). Either way it
        is one call with the resident shapes, so the kernel's tiling, sort mode and bits are the resident ones."""
        arena = self.arena
        if arena.alias is None:
            out = self._run(x, indices)
        else:
            # pruned layer, mode alias / skip: a dropped expert's pick runs its stand-in (skip: and contributes nothing)
            out = self._run(x, mx.take(arena.alias, indices).astype(indices.dtype))
            if arena.skip is not None:
                out = out * mx.take(arena.skip, indices)[..., None].astype(out.dtype)
        if arena.saliency is not None:
            arena.saliency(arena.layer, indices, out)
        return out

    def _run(self, x: mx.array, indices: mx.array) -> mx.array:
        tm = self.arena.t
        # memory probe: the staged call's shapes and allocations, no reads (values are meaningless)
        if self.arena.dry:
            return self._staged(x, indices, [])
        if (
            self.arena.warm
        ):  # every expert resident: slot ids come from the device map, no host sync
            tm["calls"] += 1
            return self.inner(x, mx.take(self.arena.map, indices).astype(indices.dtype))
        t0 = time.perf_counter()
        gap = t0 - _LAST_EXIT[0]
        mx.eval(indices)
        host = np.asarray(indices)
        if self.arena.recorder is not None:
            self.arena.recorder(self.arena.layer, host.reshape(-1, host.shape[-1]))
        distinct = [int(e) for e in np.unique(host)]
        t1 = time.perf_counter()
        tm["sync"] += t1 - t0
        tm["calls"] += 1
        decode = host.size <= 16 * host.shape[-1]  # at most 16 rows
        # a longer gap is the time between two tokens, not between two layers
        if decode and gap < _GAP_MAX_S:
            tm["dec_gap"] += gap
        if decode:
            tm["dec_calls"] += 1
            tm["dec_sync"] += t1 - t0
        if (
            _RUN is not None and _RUN.owns()
        ):  # prefill spans of one prompt run layer by layer (see layer_major)
            return self._on_stack(x, indices, _RUN.wait(self.arena, distinct))
        if len(distinct) <= self.arena.slots:
            self.arena.ensure(distinct)
            out = self.inner(x, mx.take(self.arena.map, indices).astype(indices.dtype))
            self.arena.reads(out)
            if decode:
                # Decode / a short verify window: start this layer's experts on the GPU now, so the host builds the
                # next layer's attention and router graph while they run, instead of after the next layer's sync.
                # The result is registered above, so a later load into these slots still settles it first.
                mx.async_eval(out)
                tm["overlap"] += 1
                _LAST_EXIT[0] = time.perf_counter()
                tm["dec_post"] += _LAST_EXIT[0] - t1
            return out
        return self._staged(x, indices, distinct)

    def _staged(self, x: mx.array, indices: mx.array, distinct: list[int]) -> mx.array:
        """More experts than slots: build the layer's stacked ``[E, ...]`` expert tensors for this call (resident rows
        gathered from the arena, the others read from the checkpoint), run the resident call on expert ids, and
        evaluate it so the temporary stack is freed before the next layer builds its own."""
        return self._on_stack(x, indices, self.arena.stack(distinct))

    def _on_stack(self, x: mx.array, indices: mx.array, stack: dict) -> mx.array:
        held = {}
        try:
            for (proj, kind), full in stack.items():
                mod = getattr(self.inner, proj)
                held[(proj, kind)] = getattr(mod, kind)
                setattr(mod, kind, full)
            out = self.inner(x, indices)
        finally:
            for (proj, kind), arr in held.items():
                setattr(getattr(self.inner, proj), kind, arr)
        mx.eval(out)
        return out


PENDING_BYTES = (
    1 << 20
    # a lazy result bigger than this is evaluated at once instead of being held for the next load
)
# prompt tokens one idle prefill step covers when experts stream (the spans of a step share each layer's reads)
STEP_TOKENS = 16384
# the prefix cache's checkpoint grid (a checkpoint every 2048 prompt tokens): how many a step can hold
APC_GRID = 2048
LAYER_MAJOR = {
    "steps": 0,
    "spans": 0,
    "stacks": 0,
    "snapshots": 0,
    "declined": 0,
    "fallback_rows": 0,
    "skipped": 0,
}  # engagement counters of layer-major prefill (steps run, spans in them, stacks built)
_RUN: Any = None


def streams(model: Any) -> bool:
    """This model streams experts (some layer's ``switch_mlp`` is a ``StreamedSwitch``). Per model, not per process: a
    server that unloaded a streamed model and loaded another must not run the second one's prefill as a streamed one."""
    named = getattr(model, "named_modules", None)
    if named is None:
        return False
    return any(
        isinstance(getattr(mod, "switch_mlp", None), StreamedSwitch)
        for _, mod in named()
    )


def release(arenas: list[LayerArena] | None) -> None:
    """Give back what ``attach`` took for a model that is being unloaded: the expert files (descriptors and read threads)
    and the arenas' device memory (the caller drops its reference to the list). Safe to call twice."""
    seen = set()
    for a in arenas or []:
        if a.files is not None and id(a.files) not in seen:
            seen.add(id(a.files))
            a.files.close()
        a.arrays.clear()
        a.files = None  # type: ignore[assignment]


class _LayerMajor:
    """The spans of one prompt's prefill step, run so that each streamed layer's experts are read once for all of them.

    Every span is a ``greenlet`` running its own unchanged forward. A span that reaches a streamed layer's expert call
    parks there (after its router ran); once every span has parked at the same layer, the union of their routed experts
    is read once into one stacked tensor and the spans are resumed in prompt order, each running that layer's call on
    the shared stack and then its next layer's attention (which reads the KV of the earlier spans at that layer: they
    already passed it). Each span's operations, shapes and cache updates are the ones of the span-after-span order; only
    the order of layers and spans differs, and a (token, expert) output depends on that expert's bytes alone.

    Why a coroutine and not a layer-major rewrite of the forward: the spans run each family's own upstream forward
    (GLM, Flash-Next, Qwen3.5 packed layers, any mlx-vlm family), which loops over layers inside the model; a greenlet
    parks it at the one place all of them share (the expert call) without touching any of those forwards, on the one
    thread that owns the MLX stream and the per-call model state (threads would break both)."""

    def __init__(
        self,
        fns: list[Callable[[], Any]],
        taps: list[Callable[[int, int | None], None] | None] | None = None,
    ) -> None:
        import contextvars

        self.taps = taps or [None] * len(fns)
        self.upto = [-1] * len(
            fns
        )  # per span: the last layer whose cache the span has finished updating

        self.main = greenlet.getcurrent()
        self.results: list[Any] = [None] * len(fns)
        self.parked: dict[int, tuple[LayerArena, list[int]]] = {}
        self.glets = []
        for i, fn in enumerate(fns):
            g = greenlet.greenlet(self._body(i, fn))
            g.gr_context = contextvars.copy_context()
            self.glets.append(g)
        self.owners = {id(g) for g in self.glets}
        self.stacks_built = 0

    def _body(self, i: int, fn: Callable[[], Any]) -> Callable[[], None]:
        def run(*_first: Any) -> None:  # greenlet passes the first switch's payload
            self.results[i] = fn()

        return run

    def owns(self) -> bool:
        return id(greenlet.getcurrent()) in self.owners

    def wait(self, arena: LayerArena, distinct: list[int]) -> dict:
        """Called inside a span: park until the layer's shared stack is built, then return it."""
        stack = self.main.switch((arena, distinct))
        return stack  # type: ignore[no-any-return]

    def _advance(self, k: int, payload: Any = None) -> None:
        got = self.glets[k].switch(payload)
        dead = self.glets[k].dead
        # The span has just updated the caches of the layers up to the one it parked at (or all, when finished), and
        # the next span has not started them: the state a span-by-span prefill holds after this span, layer by layer.
        hi = None if dead else got[0].layer
        tap = self.taps[k]
        if tap is not None:
            tap(self.upto[k] + 1, hi)
        if hi is not None:
            self.upto[k] = hi
        if not dead:
            self.parked[k] = got

    def run(self) -> list[Any]:
        try:
            for k in range(
                len(self.glets)
            ):  # in prompt order: span k starts after span k-1 passed its first layer
                self._advance(k)
            while self.parked:
                first = min(self.parked)
                arena = self.parked[first][0]
                group = sorted(k for k, (a, _) in self.parked.items() if a is arena)
                union = sorted({e for k in group for e in self.parked[k][1]})
                stack = arena.stack(union)
                self.stacks_built += 1
                for k in group:
                    del self.parked[k]
                    self._advance(k, stack)
                del stack
        finally:
            for g in self.glets:
                if not g.dead:
                    g.throw()  # GreenletExit: unwinds the span's own finally blocks
        return self.results


def layer_major(fns: list[Callable[[], Any]], taps: list | None = None) -> list[Any]:
    """Run the callables (the prefill spans of one prompt, in order) layer-major; returns their results in order.
    ``taps[k](lo, hi)`` is called when span ``k`` has finished updating the caches of layers ``lo..hi`` (``hi`` None: to
    the last), before the next span runs them: the moment to snapshot them for a checkpoint at the span's end."""
    global _RUN
    if len(fns) < 2 or _RUN is not None:
        return [fn() for fn in fns]
    run = _RUN = _LayerMajor(fns, taps)
    try:
        out = run.run()
        LAYER_MAJOR["steps"] += 1
        LAYER_MAJOR["spans"] += len(fns)
        LAYER_MAJOR["stacks"] += run.stacks_built
        logger.info(
            "layer-major prefill: %d spans, %d layer stacks read once",
            len(fns),
            run.stacks_built,
        )
        return out
    finally:
        _RUN = None


@contextlib.contextmanager
def dry_run(arenas: list[LayerArena] | None):
    """Run the model's forward without reading experts: the load-time memory probes measure the cache bytes per token and
    the prefill workspace, which depend on shapes only. Through the staged path they would read every routed expert of
    every layer from disk (156 s on GLM-5.3) for numbers that do not depend on those bytes."""
    arenas = arenas or []
    for a in arenas:
        a.dry = True
    try:
        yield
    finally:
        for a in arenas:
            a.dry = False


def attach(
    model: Any,
    model_dir: str | Path,
    slots: int | float,
    profile: Any = "auto",
    prune: float = 0.0,
    prune_mode: str = "mask",
    prune_criterion: str = "frequency",
    prune_saliency: dict[int, np.ndarray] | None = None,
) -> list[LayerArena]:
    """Swap every layer's ``switch_mlp`` for a ``StreamedSwitch``. ``slots``: an int (per layer) or a fraction of E.

    With a routing profile beside the checkpoint (``expert_policy``), the same total number of slots is divided
    between the layers by their traffic concentration and every arena starts with its most used experts loaded;
    without one the layers get equal shares and start empty. ``profile``: "auto" reads the shipped / learned profile of
    the checkpoint, None forces the plain policy (equal shares, empty start, LRU), a dict {layer: counts} is used as is.
    ``prune`` (0 < coverage < 1; lossy, ``YUNSHU_ESTREAM_PRUNE_COVERAGE``): each layer whose router has a score bias keeps only the
    experts that cover this share of its profiled traffic. The pruned experts get a bias of -1e9, so the router picks
    its top-k among the kept ones and renormalizes its weights over them; they are never loaded, and ``slots`` is then a
    share of the kept experts. Hash-routed layers (no bias) stay whole. Needs a profile for every layer.
    ``prune_mode="alias"``: the router is left as it is (same picks, same weights) and a pick of a dropped expert runs the
    kept expert whose router row is most similar (``expert_policy.alias_nearest``) instead of the next best expert.
    ``prune_criterion``: which experts of the (traffic-sized) kept count survive: ``frequency`` (most picked), ``reap`` or
    ``contribution`` (ranked by ``prune_saliency`` {layer: mean saliency [E]}, which "auto" reads from the profile; fails
    closed when it is missing)."""
    ExpertFiles.require()
    files = ExpertFiles(model_dir)
    found: list[
        tuple[Any, int, int, Any]
    ] = []  # (module, layer, floor, original switch)
    for name, mod in model.named_modules():
        sw = getattr(mod, "switch_mlp", None)
        m = re.search(r"layers\.(\d+)(?:\.|$)", name)
        if (
            sw is None
            or m is None
            or isinstance(sw, StreamedSwitch)
            or not streams_name(name)
        ):
            continue
        lid = int(m.group(1))
        if lid not in files.layers:
            continue
        floor = int(
            getattr(mod, "top_k", getattr(mod, "num_experts_per_tok", 1)) or 1
        )  # one row's experts must fit
        found.append((mod, lid, floor, sw))
    if not found:
        raise StreamError("attach: no switch_mlp layer matched the checkpoint")
    layers = [lid for _, lid, _, _ in found]
    experts = {lid: files.num_experts[lid] for lid in layers}
    floors = {lid: min(fl, experts[lid]) for _, lid, fl, _ in found}
    if isinstance(profile, str) and profile == "auto":
        from . import paths

        profile = expert_policy.load_profile(model_dir, paths.home())
        if prune_criterion != "frequency":
            prune_saliency = expert_policy.load_saliency(model_dir, paths.home())
    keep_of: dict[int, list[int]] = {}
    alias_of: dict[int, tuple[mx.array, mx.array | None]] = {}
    if prune > 0.0:
        keep_of = _apply_prune(
            found,
            files,
            profile,
            prune,
            floors,
            prune_mode,
            alias_of,
            prune_criterion,
            prune_saliency,
        )
        profile = {
            lid: _masked(profile[lid], keep_of[lid]) if lid in keep_of else profile[lid]
            for lid in layers
        }
        experts = {
            lid: len(keep_of[lid]) if lid in keep_of else e
            for lid, e in experts.items()
        }
        floors = {lid: min(floors[lid], experts[lid]) for lid in layers}
    uniform = {
        lid: max(
            floors[lid],
            int(round(slots * e))
            if isinstance(slots, float) and slots <= 1.0
            else int(slots),
        )
        for lid, e in experts.items()
    }
    n_of = uniform
    if profile is not None and set(layers) <= set(profile):
        total = sum(uniform.values())
        n_of = expert_policy.layer_slots(profile, layers, experts, floors, total)
    arenas: list[LayerArena] = []
    for mod, lid, _, sw in found:
        arena = LayerArena(files, lid, n_of[lid], sw, keep=keep_of.get(lid))
        arena.alias, arena.skip = alias_of.get(lid, (None, None))
        if arena.slots >= arena.eligible:
            arena.fill_all()
        elif profile is not None and lid in profile:
            arena.seed(profile[lid])
        mod.switch_mlp = StreamedSwitch(sw, arena)
        arenas.append(arena)
    from . import paths

    if keep_of:
        # a pruned session's counts must not teach the learned profile that the dropped experts are unused
        return arenas
    online = expert_policy.OnlineProfile(model_dir, paths.home())
    for arena in arenas:
        arena.online = online
        arena.autosave = lambda: autosave(arenas)
    return arenas


def _masked(counts: np.ndarray, keep: list[int]) -> np.ndarray:
    """``counts`` with every expert outside ``keep`` set to 0 (sizing and seeding then ignore the pruned ones)."""
    out = np.zeros_like(counts, dtype=np.float64)
    out[keep] = counts[keep]
    return out


def _require_maskable(lid: int, gate: Any) -> None:
    """Mode mask only works through a flat score-bias router whose top-k weights are renormalized. Anything else (group-limited
    routing, a vision bias, no renormalization, softmax scores) could pick a dropped expert or leave the weights wrong:
    fail closed and name the alternative."""
    why = None
    if int(getattr(gate, "n_group", 1) or 1) > 1:
        why = "group-limited routing (n_group > 1)"
    elif getattr(gate, "bias_vl", None) is not None or getattr(gate, "vision", False):
        why = "a vision score bias (bias_vl)"
    elif getattr(gate, "norm_topk_prob", True) is False:
        why = "norm_topk_prob = False (the kept weights would not be renormalized)"
    elif getattr(gate, "scoring_func", "sigmoid") == "softmax":
        why = "softmax scores (the kept weights would not be renormalized)"
    if why:
        raise StreamError(
            f"YUNSHU_ESTREAM_PRUNE_MODE=mask cannot prune layer {lid}: its router has {why}; use mode alias or skip"
        )


def _probe_mask(lid: int, gate: Any, keep: list[int], dropped: np.ndarray) -> None:
    """Run the masked router on fixed random inputs and require it never picks a dropped expert (a pruned expert has no
    weights: a leaked pick would silently compute with another expert's slot)."""
    rows = getattr(gate, "weight", None)
    if not isinstance(rows, mx.array) or rows.ndim != 2:
        raise StreamError(
            f"layer {lid}: the router has no [experts, hidden] weight to probe the prune mask with"
        )
    x = mx.random.normal((1, 64, int(rows.shape[1])), key=mx.random.key(0)).astype(
        mx.bfloat16
    )
    try:
        out = gate(x)
        picked = np.unique(np.asarray(out[0]).reshape(-1))
    except Exception as e:  # noqa: BLE001 - an unprobeable router is not pruned
        raise StreamError(
            f"layer {lid}: the pruned router could not be probed ({type(e).__name__}: {e})"
        ) from e
    if dropped[picked].any():
        raise StreamError(
            f"layer {lid}: the pruned router still picks dropped experts {picked[dropped[picked]].tolist()}"
        )


def _apply_prune(
    found: list,
    files: ExpertFiles,
    profile: Any,
    prune: float,
    floors: dict[int, int],
    mode: str = "mask",
    alias_of: dict[int, tuple[mx.array, mx.array | None]] | None = None,
    criterion: str = "frequency",
    saliency: dict[int, np.ndarray] | None = None,
) -> dict[int, list[int]]:
    """Choose each biased-router layer's kept experts from the profile. Mode ``mask``: push the dropped ones out of the
    router (bias -1e9: never in the top-k; the kept experts' weights renormalize as the router already does over its
    top-k). Mode ``alias``: leave the router alone and fill ``alias_of[layer]`` (dropped expert -> nearest kept expert by
    router row). Mode ``skip``: as alias, and the stand-in's output is zeroed, so the pick contributes nothing. Returns {layer: kept experts} for the layers that lost experts. Fails closed: no profile, an unknown mode,
    or no layer prunable."""
    if mode not in ("mask", "alias", "skip"):
        raise StreamError(
            f"YUNSHU_ESTREAM_PRUNE_MODE must be mask, alias or skip, not {mode!r}"
        )
    if profile is None or not all(lid in profile for _, lid, _, _ in found):
        raise StreamError(
            "YUNSHU_ESTREAM_PRUNE_COVERAGE needs a routing profile for every layer (shipped or learned): serve the model "
            "streamed first, or install a profile"
        )
    if criterion not in expert_policy.PRUNE_CRITERIA:
        raise StreamError(
            f"YUNSHU_ESTREAM_PRUNE_CRITERION must be one of {expert_policy.PRUNE_CRITERIA}, not {criterion!r}"
        )
    if criterion != "frequency" and (
        saliency is None or not all(lid in saliency for _, lid, _, _ in found)
    ):
        raise StreamError(
            f"YUNSHU_ESTREAM_PRUNE_CRITERION={criterion} needs a profile with calibrated expert saliency for every layer "
            "(scripts/research/bigmoe_calibrate.py); this checkpoint's profile has none"
        )
    keep_of: dict[int, list[int]] = {}
    for mod, lid, _, _ in found:
        gate = getattr(mod, "gate", None)
        bias = getattr(gate, "e_score_correction_bias", None)
        if not isinstance(bias, mx.array):
            # a hash-routed layer has no score bias to renormalize through: it stays whole
            continue
        if getattr(gate, "tid2eid", None) is not None or getattr(gate, "hash", False):
            # a hash-routed layer picks by token id, not by score: it stays whole (even with a vision bias)
            continue
        if mode == "mask":
            _require_maskable(lid, gate)
        n = files.num_experts[lid]
        top_k = int(
            getattr(gate, "top_k", 0) or getattr(gate, "num_experts_per_tok", 0) or 0
        )
        score = expert_policy.prune_scores(
            profile[lid], None if saliency is None else saliency[lid], criterion
        )
        # the router needs top-k kept experts
        keep = expert_policy.prune_keep(
            profile[lid], prune, max(floors[lid], top_k), score
        )
        if len(keep) >= n:
            continue
        dropped = np.ones(n, dtype=bool)
        dropped[keep] = False
        if mode != "mask":
            rows = getattr(gate, "weight", None)
            if not isinstance(rows, mx.array) or rows.ndim != 2 or rows.shape[0] != n:
                raise StreamError(
                    f"layer {lid}: the router has no [experts, hidden] weight to match stand-ins by"
                )
            assert alias_of is not None
            table = mx.array(
                expert_policy.alias_nearest(np.asarray(rows.astype(mx.float32)), keep)
            )
            alias_of[lid] = (
                table,
                mx.array(~dropped, dtype=mx.float32) if mode == "skip" else None,
            )
        else:
            # a pruned expert never reaches the router's top-k
            cast(Any, gate).e_score_correction_bias = mx.where(
                mx.array(dropped), mx.array(-1e9, dtype=bias.dtype), bias
            )
            _probe_mask(lid, gate, keep, dropped)
        keep_of[lid] = keep
    if not keep_of:
        raise StreamError(
            "YUNSHU_ESTREAM_PRUNE_COVERAGE: no layer has a biased router and a profile that leaves experts out"
        )
    return keep_of


def save_profile(
    arenas: list[LayerArena], model_dir: str | Path, online: Any = None
) -> Path | None:
    """Fold this session's routing counts into the engine's learned profile for this checkpoint (older use fades),
    stored under the engine's state dir, never beside the model: the next load of it starts from what the traffic
    actually used. None when nothing was routed through the arenas. ``online`` (an ``expert_policy.OnlineProfile``,
    the one ``attach`` made) keeps periodic folds and this one from counting a pick twice."""
    from . import paths

    if any(a.keep is not None for a in arenas):
        return None  # pruned traffic is not a routing profile
    if online is None and arenas:
        online = arenas[0].online
    if online is None:
        online = expert_policy.OnlineProfile(model_dir, paths.home())
    return cast(
        "Path | None",
        online.fold({a.layer: a.count for a in arenas if a.count.sum() > 0}),
    )


def autosave(arenas: list[LayerArena]) -> None:
    """Fold the routing counts into the learned profile when the interval has passed (called from the miss path, so a
    server that is killed rather than stopped still learned from its traffic). An I/O failure is dropped."""
    online = arenas[0].online if arenas else None
    if online is not None and online.due():
        try:
            online.fold({a.layer: a.count for a in arenas if a.count.sum() > 0})
        except OSError:
            online._last = online._clock()


def stats(arenas: list[LayerArena]) -> dict:
    hits = sum(a.hits for a in arenas)
    miss = sum(a.misses for a in arenas)
    return {
        "layers": len(arenas),
        "hits": hits,
        "misses": miss,
        "hit_rate": hits / (hits + miss) if hits + miss else None,
        "evictions": sum(a.evictions for a in arenas),
        "bytes_read": sum(a.bytes_read for a in arenas),
        "slots": sum(a.slots for a in arenas),
        "resident": sum(len(a.slot_of) for a in arenas),
        "profile_saves": arenas[0].online.saves if arenas[0].online else 0,
        "time_s": {k: sum(a.t[k] for a in arenas) for k in arenas[0].t},
    }
