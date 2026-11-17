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
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import greenlet
import mlx.core as mx
import numpy as np

from . import expert_policy

logger = logging.getLogger(__name__)

_PROJS = ("gate_proj", "up_proj", "down_proj")
_KINDS = ("weight", "scales", "biases")
_NAME = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:.*\.)?switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$")
_DTYPES = {
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "U32": mx.uint32,
    "U8": mx.uint8,
    "I32": mx.int32,
}
PACK_DIR = "estream-pack"
MIN_RESIDENT = 0.10  # smallest resident share the automatic choice picks


def pack_dir(model_dir: str | Path, create: bool = False) -> Path | None:
    """The contiguous-expert copy of a checkpoint: a sibling directory ``<model>.estream-pack`` (never inside the
    model's own folder), or, for packs written earlier, ``<model>/estream-pack``. None when there is none."""
    d = Path(model_dir)
    side = d.with_name(d.name + ".estream-pack")
    inner = d / PACK_DIR
    if side.is_dir():
        return side
    if inner.is_dir():
        return inner
    return side if create else None
F_NOCACHE = 48  # macOS fcntl: do not keep the pages read in the buffer cache


def _expert_key(name: str) -> tuple[int, str, str] | None:
    """(layer, projection, kind) of a routed-expert tensor that streaming serves; None for anything else
    (draft-head experts and every non-expert tensor stay in the checkpoint's shards)."""
    m = _NAME.search(name)
    if m is None or ".mtp." in name or name.startswith("mtp."):
        return None
    return int(m.group(1)), m.group(2), m.group(3)


class StreamError(RuntimeError):
    """A read or layout problem. Streaming never falls back to wrong weights: it raises."""


class Slice:
    """Where one stacked expert tensor lives: expert ``e`` is ``nbytes`` bytes at ``offset + e * nbytes``."""

    __slots__ = ("path", "offset", "nbytes", "shape", "dtype")

    def __init__(self, path: str, offset: int, nbytes: int, shape: tuple, dtype: Any) -> None:
        self.path, self.offset, self.nbytes, self.shape, self.dtype = path, offset, nbytes, shape, dtype


class ExpertFiles:
    """Layout of the routed-expert tensors of a checkpoint, from its safetensors headers (no tensor data read)."""

    def __init__(self, model_dir: str | Path, nocache: bool = True, threads: int = 32) -> None:
        self.dir = Path(model_dir)
        self.nocache = nocache
        self.align = NOCACHE_ALIGN if nocache else 1
        self.layers: dict[int, dict[tuple[str, str], Slice]] = {}
        self.num_experts: dict[int, int] = {}
        self._fds: dict[str, int] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="estream-read")
        self.packed: dict[int, tuple[str, int, dict[tuple[str, str], int]]] = {}  # layer -> (file, record bytes, key -> offset)
        index = self.dir / "model.safetensors.index.json"
        if index.exists():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            files = [p.name for p in sorted(self.dir.glob("*.safetensors"))]
        for fn in files:
            self._scan(str(self.dir / fn))
        self.in_shards = set(self.layers)  # layers whose expert tensors are still in the safetensors (not slimmed)
        self.slim = False
        self._load_pack()
        if not self.layers:
            raise StreamError(f"no routed-expert tensors (switch_mlp.*) in {self.dir}")

    def _load_pack(self) -> None:
        pdir = pack_dir(self.dir)
        man = None if pdir is None else pdir / "manifest.json"
        if man is None or not man.exists():
            return
        info = json.loads(man.read_text())
        self.slim = bool(info.get("slim"))
        for lid, ent in info["layers"].items():
            lid = int(lid)
            if lid not in self.layers:  # the shards were slimmed: the layout comes from the manifest
                lay = ent.get("layout")
                if lay is None:
                    continue
                self.num_experts[lid] = int(lay["experts"])
                self.layers[lid] = {
                    tuple(k.split("/")): Slice(
                        str(pdir / ent["file"]), 0, int(v["nbytes"]), tuple(v["shape"]), _DTYPES[v["dtype"]]
                    )
                    for k, v in lay["keys"].items()
                }
            offs = {tuple(k.split("/")): v for k, v in ent["offsets"].items()}
            path = str(pdir / ent["file"])
            if os.path.getsize(path) != ent["record"] * self.num_experts[lid]:
                raise StreamError(f"{path}: size does not match the manifest (re-run the pack step)")
            if set(offs) != set(self.layers[lid]):
                raise StreamError(f"layer {lid}: pack tensors differ from the checkpoint")
            self.packed[lid] = (path, ent["record"], offs)

    def _scan(self, path: str) -> None:
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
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
                raise StreamError(f"{name}: {hi - lo} bytes do not split into {experts} experts")
            self.num_experts[lid] = experts
            self.layers.setdefault(lid, {})[(proj, kind)] = Slice(
                path, base + lo, (hi - lo) // experts, shape[1:], _DTYPES[ent["dtype"]]
            )

    def expert_bytes(self, layer: int) -> int:
        return sum(s.nbytes for s in self.layers[layer].values())

    def _fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            with self._lock:
                fd = self._fds.get(path)
                if fd is None:
                    import fcntl

                    fd = os.open(path, os.O_RDONLY)
                    if self.nocache:
                        fcntl.fcntl(fd, F_NOCACHE, 1)
                    self._fds[path] = fd
        return fd

    def read(self, layer: int, experts: list[int], packed: bool = True) -> dict[tuple[str, str], np.ndarray]:
        """The bytes of ``experts`` of one layer: ``(proj, kind) -> uint8 [n, nbytes]`` (parallel preads)."""
        out: dict[tuple[str, str], np.ndarray] = {}
        jobs = []
        if packed and layer in self.packed:  # one contiguous record per expert: a single read each
            path, rec, offs = self.packed[layer]
            buf = np.empty((len(experts), rec), dtype=np.uint8)
            fd = self._fd(path)
            futs = [
                self._pool.submit(_read_chunk, [(fd, e * rec, memoryview(buf[i]))], self.align) for i, e in enumerate(experts)
            ]
            for fut in futs:
                fut.result()
            for key, sl in self.layers[layer].items():
                out[key] = np.ascontiguousarray(buf[:, offs[key] : offs[key] + sl.nbytes])
            return out
        for key, sl in self.layers[layer].items():
            buf = np.empty((len(experts), sl.nbytes), dtype=np.uint8)
            out[key] = buf
            fd = self._fd(sl.path)
            for i, e in enumerate(experts):
                jobs.append((fd, sl.offset + e * sl.nbytes, memoryview(buf[i])))
        step = max(1, len(jobs) // (self._pool._max_workers * 2) or 1)
        chunks = [jobs[i : i + step] for i in range(0, len(jobs), step)]
        for fut in [self._pool.submit(_read_chunk, c, self.align) for c in chunks]:
            fut.result()  # a failed or short read raises here (never silently wrong)
        return out

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


NOCACHE_ALIGN = 4096  # F_NOCACHE only bypasses the page cache for reads whose offset is a multiple of this (measured)
_scratch = threading.local()


def _read_chunk(chunk: list, align: int = 1) -> None:
    for fd, offset, view in chunk:
        _pread_exact(fd, offset, view, align)


def _pread_exact(fd: int, offset: int, view: memoryview, align: int = 1) -> None:
    """Fill ``view`` from ``fd`` at ``offset``. With ``align`` > 1 (an F_NOCACHE fd) a read whose start is not a multiple
    of ``align`` is widened to the enclosing aligned span and copied out: on macOS an unaligned F_NOCACHE read goes through
    the page cache (about half the bytes of a GLM expert stream stayed cached), an aligned one does not."""
    n = len(view)
    lo = offset - offset % align
    hi = -(-(offset + n) // align) * align
    if align == 1 or (lo == offset and hi == offset + n):
        got = os.preadv(fd, [view], offset)
        if got != n:
            raise StreamError(f"short expert read: {got} of {n} bytes at {offset}")
        return
    buf = getattr(_scratch, "buf", None)
    if buf is None or len(buf) < hi - lo:
        buf = _scratch.buf = np.empty(max(hi - lo, 1 << 20), dtype=np.uint8)
    got = os.preadv(fd, [memoryview(buf)[: hi - lo]], lo)
    if got < offset + n - lo:  # the widened tail may run past the end of the file: only the wanted bytes must be there
        raise StreamError(f"short expert read: {max(0, got - (offset - lo))} of {n} bytes at {offset}")
    np.frombuffer(view, dtype=np.uint8)[:] = buf[offset - lo : offset - lo + n]


def _dtype_name(dtype: Any) -> str:
    for name, d in _DTYPES.items():
        if d == dtype:
            return name
    raise StreamError(f"unsupported expert dtype {dtype}")


def weights_delta(model_dir: str | Path, resident: float) -> int:
    """Bytes to add to the on-disk size of the shards to get the weight memory at ``resident`` (a fraction of each
    layer's experts): minus the experts left on disk when the shards still hold them, plus the resident share when
    they were slimmed away (only the pack holds them)."""
    if not 0.0 < resident < 1.0:
        return 0
    files = ExpertFiles(model_dir, threads=1)
    try:
        delta = 0
        for lid, e in files.num_experts.items():
            keep = max(1, int(round(resident * e)))
            eb = files.expert_bytes(lid)
            delta += keep * eb if lid not in files.in_shards else -(e - keep) * eb
        return delta
    finally:
        files.close()


def placeholders(model_dir: str | Path, names: Any) -> dict[str, mx.array]:
    """Lazy zero tensors (weight, scales, biases) for the routed-expert projections of a slimmed checkpoint, which no
    longer stores them: ``names`` are the model's parameter names; the quantization predicate and the loader get the
    stored shapes, and ``attach`` replaces the tensors with arenas before anything evaluates them."""
    wanted = {n.rsplit(".", 1)[0]: _expert_key(n) for n in names if _expert_key(n) is not None}
    if not wanted:
        return {}
    files = ExpertFiles(model_dir, threads=1)
    try:
        out = {}
        for base, key in wanted.items():
            lid, proj, _ = key  # type: ignore[misc]
            if lid in files.in_shards or lid not in files.layers:
                continue
            for (p, kind), sl in files.layers[lid].items():
                if p == proj:
                    out[f"{base}.{kind}"] = mx.zeros((files.num_experts[lid], *sl.shape), dtype=sl.dtype)
        return out
    finally:
        files.close()


def slim(model_dir: str | Path, check: int = 4) -> dict:
    """Drop the routed-expert tensors from a checkpoint copy's safetensors once ``estream-pack`` holds them (the copy
    then stores every expert once). Verifies ``check`` experts a layer byte for byte against the pack first. Only for
    checkpoint copies kept for streaming: a resident load of a slimmed copy has no experts."""
    d = Path(model_dir)
    files = ExpertFiles(d, nocache=False, threads=8)
    if files.slim and not files.in_shards:
        files.close()
        return {"layers": 0, "freed_bytes": 0}
    if not files.packed:
        files.close()
        raise StreamError("slim needs the pack (run pack first)")
    r = np.random.RandomState(0)
    for lid in sorted(files.in_shards):
        e = files.num_experts[lid]
        pick = sorted({0, e - 1, *[int(x) for x in r.randint(0, e, check)]})
        a, b = files.read(lid, pick, packed=False), files.read(lid, pick, packed=True)
        if any(not np.array_equal(a[k], b[k]) for k in a):
            files.close()
            raise StreamError(f"layer {lid}: pack differs from the shards; not slimming")
    man = pack_dir(d) / "manifest.json"  # type: ignore[operator]
    info = json.loads(man.read_text())
    for lid, ent in info["layers"].items():  # a pack written before layouts were recorded gets its layout now
        if "layout" not in ent and int(lid) in files.in_shards:
            lay = files.layers[int(lid)]
            ent["layout"] = {
                "experts": files.num_experts[int(lid)],
                "keys": {"/".join(k): {"shape": list(v.shape), "nbytes": v.nbytes, "dtype": _dtype_name(v.dtype)}
                         for k, v in lay.items()},
            }
    man.write_text(json.dumps(info))
    freed = 0
    index = d / "model.safetensors.index.json"
    wmap = json.loads(index.read_text()) if index.exists() else None
    for path in sorted({sl.path for lay in files.layers.values() for sl in lay.values() if sl.path.endswith(".safetensors")}):
        freed += _rewrite_without_experts(Path(path), wmap)
    if wmap is not None:
        wmap["weight_map"] = {k: v for k, v in wmap["weight_map"].items() if _expert_key(k) is None}
        index.write_text(json.dumps(wmap, indent=2))
    info["slim"] = True
    man.write_text(json.dumps(info))
    n = len(files.in_shards)
    files.close()
    return {"layers": n, "freed_bytes": freed}


def _rewrite_without_experts(path: Path, wmap: Any) -> int:
    """``path`` without its streamed expert tensors (written beside it, then renamed over it); bytes freed."""
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
    base = 8 + n
    keep = {k: v for k, v in header.items() if k != "__metadata__" and _expert_key(k) is None}
    if len(keep) == len(header) - ("__metadata__" in header):
        return 0
    before = path.stat().st_size
    if not keep:
        path.unlink()
        return before
    new_header: dict[str, Any] = {}
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    pos = 0
    order = []
    for k, v in keep.items():
        lo, hi = v["data_offsets"]
        new_header[k] = {**v, "data_offsets": [pos, pos + hi - lo]}
        order.append((lo, hi))
        pos += hi - lo
    blob = json.dumps(new_header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    tmp = path.with_name(path.name + ".slim")
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(blob)) + blob)
        for lo, hi in order:
            src.seek(base + lo)
            left = hi - lo
            while left:
                chunk = src.read(min(left, 64 << 20))
                if not chunk:
                    raise StreamError(f"{path}: short read while slimming")
                dst.write(chunk)
                left -= len(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(tmp, path)
    return before - path.stat().st_size


def streamed_bytes(model_dir: str | Path, resident: float) -> int:
    """Bytes of routed experts that stay on disk at ``resident`` (a fraction of each layer's experts): what admission
    must not count as loaded weights."""
    if not 0.0 < resident < 1.0:
        return 0
    files = ExpertFiles(model_dir, threads=1)
    try:
        total = 0
        for lid, e in files.num_experts.items():
            keep = max(1, int(round(resident * e)))
            total += (e - keep) * files.expert_bytes(lid)
        return total
    finally:
        files.close()


def experts_total(model_dir: str | Path) -> int:
    """Bytes of the routed experts of a checkpoint (0 when it has no stackable experts)."""
    try:
        files = ExpertFiles(model_dir, threads=1)
    except StreamError:
        return 0
    try:
        return sum(e * files.expert_bytes(lid) for lid, e in files.num_experts.items())
    finally:
        files.close()


def pack(model_dir: str | Path, workers: int = 8) -> dict:
    """Offline, lossless: rewrite each layer's stacked expert tensors as one contiguous record per expert
    (``<model>/estream-pack/layer_N.bin`` + ``manifest.json``), so a miss is one read per expert instead of nine."""
    files = ExpertFiles(model_dir, nocache=False)
    out = pack_dir(model_dir, create=True)
    out.mkdir(exist_ok=True)
    layers: dict[str, Any] = {}
    for lid in sorted(files.layers):
        keys = sorted(files.layers[lid])
        offs, rec = {}, 0
        for k in keys:
            offs[k] = rec
            rec += files.layers[lid][k].nbytes
        e = files.num_experts[lid]
        name = f"layer_{lid}.bin"
        with open(out / (name + ".tmp"), "wb") as fh:
            for lo in range(0, e, 32):
                got = files.read(lid, list(range(lo, min(e, lo + 32))))
                n = min(e, lo + 32) - lo
                block = np.empty((n, rec), dtype=np.uint8)
                for k in keys:
                    block[:, offs[k] : offs[k] + files.layers[lid][k].nbytes] = got[k]
                fh.write(block.tobytes())
        os.replace(out / (name + ".tmp"), out / name)
        layers[str(lid)] = {
            "file": name,
            "record": rec,
            "offsets": {"/".join(k): v for k, v in offs.items()},
            "layout": {
                "experts": e,
                "keys": {
                    "/".join(k): {"shape": list(files.layers[lid][k].shape), "nbytes": files.layers[lid][k].nbytes,
                                  "dtype": _dtype_name(files.layers[lid][k].dtype)}
                    for k in keys
                },
            },
        }
    (out / "manifest.json").write_text(json.dumps({"version": 2, "slim": False, "layers": layers}))
    files.close()
    return {"layers": len(layers)}


class LayerArena:
    """``slots`` expert slots of one layer plus the expert -> slot table and an LRU order."""

    def __init__(self, files: ExpertFiles, layer: int, slots: int, switch: Any) -> None:
        self.files, self.layer = files, layer
        self.num_experts = files.num_experts[layer]
        self.slots = max(1, min(slots, self.num_experts))
        self.slot_of: dict[int, int] = OrderedDict()  # expert -> slot, LRU first
        self.free = list(range(self.slots))
        self.arrays: dict[tuple[str, str], mx.array] = {}
        for (proj, kind), sl in files.layers[layer].items():
            mod = getattr(switch, proj)
            cur = getattr(mod, kind)
            if tuple(cur.shape) != (self.num_experts, *sl.shape) or cur.dtype != sl.dtype:
                raise StreamError(
                    f"layer {layer} {proj}.{kind}: model has {tuple(cur.shape)} {cur.dtype}, "
                    f"file has {(self.num_experts, *sl.shape)} {sl.dtype}"
                )
            arr = mx.zeros((self.slots, *sl.shape), dtype=sl.dtype)
            setattr(mod, kind, arr)
            self.arrays[(proj, kind)] = arr
        mx.eval(list(self.arrays.values()))
        self.hits = self.misses = self.evictions = 0
        self.bytes_read = 0
        self.count = np.zeros(self.num_experts)  # how often each expert was routed to (the routing profile of this session)
        self.recorder: Any = None  # optional callable(layer, host picks [rows, k]): routing traces for offline replay
        self.map = mx.zeros((self.num_experts,), dtype=mx.int32)  # expert -> slot on the device (valid for resident experts)
        self.warm = False
        self.dry = False  # probe mode: calls run on the arena's current bytes, no routing sync and no reads (see dry_run)
        self.t = {"sync": 0.0, "read": 0.0, "write": 0.0, "remap": 0.0, "dispatch": 0.0, "build": 0.0, "calls": 0, "miss_calls": 0}

    def ensure(self, wanted: list[int]) -> dict[int, int]:
        """Slots of ``wanted`` (distinct experts, at most ``self.slots``), reading the missing ones."""
        if len(wanted) > self.slots:
            raise StreamError("more experts than slots in one group")
        pin = set(wanted)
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
        victims: list[int] = []
        targets: list[int] = []
        for _ in missing:
            if free:
                targets.append(free.pop())
            else:
                victim = next(v for v in self.slot_of if v not in pin and v not in victims)
                victims.append(victim)
                targets.append(self.slot_of[victim])
        t0 = time.perf_counter()
        data = self.files.read(self.layer, missing)  # a failed read raises here, before anything is mutated
        t1 = time.perf_counter()
        self.t["read"] += t1 - t0
        self.t["miss_calls"] += 1
        try:
            self._write(targets, data)
            self.t["write"] += time.perf_counter() - t1
        except BaseException:
            # A failed write may have half-filled the evicted slots: their experts are unmapped, nothing is published.
            for v in victims:
                self.free.append(self.slot_of.pop(v))
            raise
        for v in victims:
            del self.slot_of[v]
        self.evictions += len(victims)
        self.free = free
        for e, s in zip(missing, targets):
            self.slot_of[e] = s
        self.map[mx.array(np.asarray(missing, dtype=np.int32))] = mx.array(np.asarray(targets, dtype=np.int32))
        self.warm = len(self.slot_of) == self.num_experts
        self.bytes_read += sum(b.nbytes for b in data.values())
        return {e: self.slot_of[e] for e in wanted}

    def chunks(self, picks: mx.array):
        """For a fused kernel that routes on the device: yield row ranges ``(lo, hi)`` of ``picks`` [R, k] whose experts
        fit the arena, each with its experts already resident (the expert -> slot ``self.map`` is valid for them).
        One range when everything fits (always, once the arena is full); a range ends where the next row would
        push the distinct experts past the slots. Rows are independent in the kernels, so chunking never changes a row."""
        if self.warm or self.dry:
            yield 0, int(picks.shape[0])
            return
        mx.eval(picks)
        host = np.asarray(picks)
        if self.recorder is not None:
            self.recorder(self.layer, host)
        lo, cur = 0, set()
        for r in range(host.shape[0]):
            row = {int(e) for e in host[r]}
            if len(row) > self.slots:
                raise StreamError(f"layer {self.layer}: {len(row)} experts for one row, arena has {self.slots} slots")
            if len(cur | row) > self.slots:
                self.ensure(sorted(cur))
                yield lo, r
                lo, cur = r, set()
            cur |= row
        self.ensure(sorted(cur))
        yield lo, host.shape[0]

    def stack(self, distinct: list[int]) -> dict[tuple[str, str], mx.array]:
        """The layer's stacked ``[E, ...]`` expert tensors for a call that routes to ``distinct``: the resident experts'
        rows gathered from the arena, the others read from the checkpoint (the rows no one routes to hold stale bytes
        and are never read). The arena itself is not changed."""
        missing = [e for e in distinct if e not in self.slot_of]
        data = self.files.read(self.layer, missing) if missing else {}
        self.hits += len(distinct) - len(missing)
        self.misses += len(missing)
        self.bytes_read += sum(b.nbytes for b in data.values())
        miss_idx = mx.array(np.asarray(missing, dtype=np.int32)) if missing else None
        out = {}
        for (proj, kind), arr in self.arrays.items():
            full = mx.take(arr, self.map, axis=0)  # resident experts' rows are valid, the others are overwritten
            if missing:
                sl = self.files.layers[self.layer][(proj, kind)]
                full[miss_idx] = mx.array(data[(proj, kind)]).view(sl.dtype).reshape(len(missing), *sl.shape)
            out[(proj, kind)] = full
        return out

    def seed(self, counts: np.ndarray) -> None:
        """Load the experts the routing profile says are used most, most used first, until the slots are full."""
        order = expert_policy.seed_order(counts)[: self.slots]
        for i in range(0, len(order), 32):
            self.ensure(order[i : i + 32])
            mx.eval(list(self.arrays.values()))
        self.count[:] = 0  # the seed is not traffic

    def fill_all(self, batch: int = 32) -> None:
        """Load every expert (a full arena): afterwards ``warm`` holds and calls never sync with the host."""
        for i in range(0, self.num_experts, batch):
            self.ensure(list(range(i, min(i + batch, self.num_experts))))
            mx.eval(list(self.arrays.values()))  # materialise per batch: no pile of pending writes holding every row

    def _write(self, targets: list[int], data: dict) -> None:
        n = len(targets)
        idx = mx.array(np.asarray(targets, dtype=np.int32))
        for key, buf in data.items():
            sl = self.files.layers[self.layer][key]
            rows = mx.array(buf).view(sl.dtype).reshape(n, *sl.shape)
            arr = self.arrays[key]
            if n == 1:
                arr[targets[0] : targets[0] + 1] = rows
            else:
                arr[idx] = rows
        # No eval here: the arena stays a lazy chain that this layer's gather consumes (oMLX measured an eval of every
        # resident tensor per miss at +22%).


_LAST_EXIT = [0.0]


class StreamedSwitch:
    """Drop-in for a ``SwitchGLU``: same call, experts served from a ``LayerArena``."""

    def __init__(self, inner: Any, arena: LayerArena) -> None:
        self.inner = inner
        self.arena = arena

    # No attribute delegation on purpose: code that finds ``up_proj`` / ``gate_proj`` / ``down_proj`` on a switch
    # (the speculative verifier's own expert call, the fused gather kernels) would run them on the arena with
    # expert ids instead of slot ids. Without them those callers take the plain ``switch_mlp(x, inds)`` call.

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """The resident ``SwitchGLU`` call. When the step's experts fit the arena it runs on slot ids; when they do
        not (a large prefill chunk) it runs on this layer's experts staged for the step (``_staged``). Either way it
        is one call with the resident shapes, so the kernel's tiling, sort mode and bits are the resident ones."""
        tm = self.arena.t
        if self.arena.dry:  # memory probe: the staged call's shapes and allocations, no reads (values are meaningless)
            return self._staged(x, indices, [])
        if self.arena.warm:  # every expert resident: slot ids come from the device map, no host sync
            tm["calls"] += 1
            return self.inner(x, mx.take(self.arena.map, indices).astype(indices.dtype))
        t0 = time.perf_counter()
        mx.eval(indices)
        host = np.asarray(indices)
        if self.arena.recorder is not None:
            self.arena.recorder(self.arena.layer, host.reshape(-1, host.shape[-1]))
        distinct = [int(e) for e in np.unique(host)]
        tm["sync"] += time.perf_counter() - t0
        tm["calls"] += 1
        if _RUN is not None and _RUN.owns():  # prefill spans of one prompt run layer by layer (see layer_major)
            return self._on_stack(x, indices, _RUN.wait(self.arena, distinct))
        if len(distinct) <= self.arena.slots:
            self.arena.ensure(distinct)
            return self.inner(x, mx.take(self.arena.map, indices).astype(indices.dtype))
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


STEP_TOKENS = 16384  # prompt tokens one idle prefill step covers when experts stream (the spans of a step share each layer's reads)
APC_GRID = 2048  # the prefix cache's checkpoint grid (a checkpoint every 2048 prompt tokens): how many a step can hold
LAYER_MAJOR = {"steps": 0, "spans": 0, "stacks": 0, "snapshots": 0, "declined": 0, "fallback_rows": 0, "skipped": 0}  # engagement counters of layer-major prefill (steps run, spans in them, stacks built)
_RUN: Any = None
def streams(model: Any) -> bool:
    """This model streams experts (some layer's ``switch_mlp`` is a ``StreamedSwitch``). Per model, not per process: a
    server that unloaded a streamed model and loaded another must not run the second one's prefill as a streamed one."""
    named = getattr(model, "named_modules", None)
    if named is None:
        return False
    return any(isinstance(getattr(mod, "switch_mlp", None), StreamedSwitch) for _, mod in named())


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

    def __init__(self, fns: list[Callable[[], Any]], taps: list[Callable[[int, int | None], None] | None] | None = None) -> None:
        import contextvars

        self.taps = taps or [None] * len(fns)
        self.upto = [-1] * len(fns)  # per span: the last layer whose cache the span has finished updating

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
            for k in range(len(self.glets)):  # in prompt order: span k starts after span k-1 passed its first layer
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
        logger.info("layer-major prefill: %d spans, %d layer stacks read once", len(fns), run.stacks_built)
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
    model: Any, model_dir: str | Path, slots: int | float, nocache: bool = True, profile: Any = "auto"
) -> list[LayerArena]:
    """Swap every layer's ``switch_mlp`` for a ``StreamedSwitch``. ``slots``: an int (per layer) or a fraction of E.

    With a routing profile beside the checkpoint (``expert_policy``), the same total number of slots is divided
    between the layers by their traffic concentration and every arena starts with its most used experts loaded;
    without one the layers get equal shares and start empty. ``profile``: "auto" reads the shipped / learned profile of
    the checkpoint, None forces the plain policy (equal shares, empty start, LRU), a dict {layer: counts} is used as is."""
    files = ExpertFiles(model_dir, nocache=nocache)
    found: list[tuple[Any, int, int, Any]] = []  # (module, layer, floor, original switch)
    for name, mod in model.named_modules():
        sw = getattr(mod, "switch_mlp", None)
        m = re.search(r"layers\.(\d+)(?:\.|$)", name)
        if sw is None or m is None or isinstance(sw, StreamedSwitch) or "mtp" in name:
            continue
        lid = int(m.group(1))
        if lid not in files.layers:
            continue
        floor = int(getattr(mod, "top_k", getattr(mod, "num_experts_per_tok", 1)) or 1)  # one row's experts must fit
        found.append((mod, lid, floor, sw))
    if not found:
        raise StreamError("attach: no switch_mlp layer matched the checkpoint")
    layers = [lid for _, lid, _, _ in found]
    experts = {lid: files.num_experts[lid] for lid in layers}
    floors = {lid: min(fl, experts[lid]) for _, lid, fl, _ in found}
    uniform = {
        lid: max(floors[lid], int(round(slots * e)) if isinstance(slots, float) and slots <= 1.0 else int(slots))
        for lid, e in experts.items()
    }
    if isinstance(profile, str) and profile == "auto":
        from . import paths

        profile = expert_policy.load_profile(model_dir, paths.home())
    n_of = uniform
    if profile is not None and set(layers) <= set(profile):
        n_of = expert_policy.layer_slots(profile, layers, experts, floors, sum(uniform.values()))
    arenas: list[LayerArena] = []
    for mod, lid, _, sw in found:
        arena = LayerArena(files, lid, n_of[lid], sw)
        if arena.slots >= arena.num_experts:
            arena.fill_all()
        elif profile is not None and lid in profile:
            arena.seed(profile[lid])
        mod.switch_mlp = StreamedSwitch(sw, arena)
        arenas.append(arena)
    return arenas


def save_profile(arenas: list[LayerArena], model_dir: str | Path) -> Path | None:
    """Fold this session's routing counts into the engine's learned profile for this checkpoint (older use fades),
    stored under the engine's state dir, never beside the model: the next load of it starts from what the traffic
    actually used. None when nothing was routed through the arenas."""
    from . import paths

    new = {a.layer: a.count.copy() for a in arenas if a.count.sum() > 0}
    if not new:
        return None
    home = paths.home()
    merged = expert_policy.merge_counts(expert_policy.load_profile(model_dir, home), new)
    return expert_policy.save_learned_profile(model_dir, merged, home)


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
        "time_s": {k: sum(a.t[k] for a in arenas) for k in arenas[0].t},
    }
