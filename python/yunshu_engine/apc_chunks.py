"""Content-addressed chunks for the SSD tier's exact checkpoints.

A checkpoint of a long hybrid-model conversation is almost all attention K/V and indexer keys, arrays with one
axis per token (Qwen4 at 536K tokens: 13.9 GB, of which 0.06 GB is recurrent state). Each turn of that
conversation stored the whole of it again, although the previous turn's file already held all but the last few
thousand rows: production 12-11 wrote 13.9 GB per turn (4-11 s of writer time), and a 48 GiB tier held three
turns of one conversation, so a second conversation pushed the first one's only useful copy out (four
250-310 s cold re-prefills of a 450-515K-token agent in two hours).

A checkpoint file now keeps its small arrays and the last ``< CHUNK_TOKENS`` rows of every per-token array. The
full ``CHUNK_TOKENS``-row ranges before that go to chunk files named by the xxh3-128 hash of their bytes (with
each array's name, dtype and shape), so a range already on disk is referenced instead of written. An array that
runs slower than the tokens -- Qwen4's quarter-resolution index blocks, one row per four tokens -- is cut on its
own rows (a manifest ``rates`` field says which, and how many), so the 54.7 MiB of block summaries a long
conversation rewrote every store are shared too. Two
checkpoints share a chunk only when the bytes are identical, never because the tokens are: a range recomputed
cold (Qwen4's prefill is not split-invariant) is a different chunk. A restore concatenates the same bytes back,
so a hit is the checkpoint that was stored, bit for bit.

Pure numpy and file I/O: the writer thread never runs an MLX op.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np

CHUNK_TOKENS = 16384
SUFFIX = ".apcchunk"
META_KEY = "yunshu_chunks"
PREFIX = "chunk_"
DATA_HASH = "yunshu_data_hash"

_ST_DTYPE = {
    "bfloat16": "BF16",
    "float16": "F16",
    "float32": "F32",
    "float64": "F64",
    "int8": "I8",
    "int16": "I16",
    "int32": "I32",
    "int64": "I64",
    "uint8": "U8",
    "uint16": "U16",
    "uint32": "U32",
    "uint64": "U64",
    "bool": "BOOL",
}


def st_dtype(array: Any) -> str | None:
    """The safetensors dtype string of an MLX array, or None for one it cannot hold."""
    return _ST_DTYPE.get(str(array.dtype).rsplit(".", 1)[-1])


def byte_view(array: Any) -> np.ndarray | None:
    """An evaluated, C-contiguous MLX array as uint8 of shape ``(*shape, itemsize)``, without a copy; None when the
    buffer is strided (the caller then writes the checkpoint whole)."""
    try:
        mv = memoryview(array)
    except (TypeError, ValueError, RuntimeError):
        return None
    if not mv.c_contiguous:
        return None
    item = mv.itemsize
    flat = np.frombuffer(mv.cast("B"), dtype=np.uint8)
    return flat.reshape(*tuple(int(d) for d in array.shape), item)


def seq_axes(
    arrays: dict[str, Any],
    n_tokens: int,
    rates: dict[str, tuple[int, int]] | None = None,
) -> dict[str, int]:
    """Arrays with exactly one axis of ``n_tokens`` entries: the per-token rows a chunk splits. A name in ``rates``
    (name -> (rows per token, rows), from :func:`block_rates`) takes the axis of its own ``rows`` instead, so an
    array that runs slower than the tokens is cut and shared on its own rows."""
    out = {}
    for name, a in arrays.items():
        want = rates[name][1] if rates and name in rates else n_tokens
        axes = [i for i, d in enumerate(a.shape) if int(d) == want]
        if len(axes) == 1:
            out[name] = axes[0]
    return out


def block_rates(
    arrays: dict[str, Any], n_tokens: int, declared: dict[str, int]
) -> dict[str, tuple[int, int]]:
    """The declared arrays that run at their own row rate: ``{name: (rows per token, rows)}``.

    ``declared`` names the arrays whose cache produced them runs at a fixed number of tokens per row (Qwen4's
    quarter-resolution index blocks: one row per four tokens). An entry is kept only when that array really has one
    axis of ``n_tokens // rate`` rows; anything else -- an axis that is ambiguous, a name that is not in the
    checkpoint -- is dropped and the array is written whole, as before.

    A length the rate does not divide needs no special case: a chunk covers ``CHUNK_TOKENS // rate`` whole rows and
    the rows past the last chunk border stay in the checkpoint's own file, exactly as the tokens of a chunk's tail do
    for a per-token array. The cache itself holds ``n_tokens // rate`` rows, so the tokens of an incomplete last row
    are in no array to begin with."""
    out: dict[str, tuple[int, int]] = {}
    for name, rate in declared.items():
        a = arrays.get(name)
        if a is None or rate < 2:
            continue
        width = chunk_rows(CHUNK_TOKENS, rate)
        if width is None:
            continue
        # one case is left that no chunk can take: a length whose rows end exactly on a chunk border has no row past
        # the last one, and a safetensors file cannot hold a zero-extent array ("cannot cast view with zeros in shape").
        # Such a checkpoint keeps the array whole, as every checkpoint without a rate always did.
        if n_tokens // rate == full_chunks(n_tokens) * width:
            continue
        n_rows = n_tokens // rate
        axes = [i for i, d in enumerate(a.shape) if int(d) == n_rows]
        if len(axes) == 1:
            out[name] = (rate, n_rows)
    return out


def chunk_rows(chunk_tokens: int, rate: int) -> int | None:
    """Rows one chunk holds for an array whose rows run at ``rate`` tokens each; None when a chunk border would fall
    inside a row (the rate does not divide the chunk), which keeps that array out of the chunks."""
    return chunk_tokens // rate if rate >= 1 and chunk_tokens % rate == 0 else None


def full_chunks(n_tokens: int) -> int:
    """Full chunk ranges of a checkpoint; the tail (1..CHUNK_TOKENS rows) stays in the checkpoint's own file."""
    return max(0, (n_tokens - 1) // CHUNK_TOKENS)


def rows(view: np.ndarray, axis: int, start: int, stop: int) -> np.ndarray:
    idx: list[Any] = [slice(None)] * view.ndim
    idx[axis] = slice(start, stop)
    return np.ascontiguousarray(view[tuple(idx)])


def chunk_id(tensors: dict[str, tuple[str, list[int], np.ndarray]]) -> str:
    import xxhash

    h = xxhash.xxh3_128()
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        h.update(json.dumps([name, dtype, shape]).encode())
        h.update(memoryview(data).cast("B"))
    return cast(str, h.hexdigest())


def chunk_path(directory: Path, cid: str) -> Path:
    return directory / f"{PREFIX}{cid}{SUFFIX}"


def is_chunk(path: Path) -> bool:
    return path.name.startswith(PREFIX) and path.name.endswith(SUFFIX)


def write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], np.ndarray]],
    metadata: dict[str, str] | None = None,
) -> int:
    """Write ``{name: (dtype, shape, contiguous bytes)}`` as a safetensors file (temp + rename, fsynced); returns its
    size. ``mx.load`` reads it back bit for bit."""
    header: dict[str, Any] = {}
    offset = 0
    order = sorted(tensors)
    for name in order:
        dtype, shape, data = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + data.nbytes],
        }
        offset += data.nbytes
    if metadata:
        # the checkpoint's own file has no name to check it by: its data hash goes into the header
        import xxhash

        data_hash = xxhash.xxh3_128()
        for name in order:
            data_hash.update(memoryview(tensors[name][2]).cast("B"))
        header["__metadata__"] = {**metadata, DATA_HASH: data_hash.hexdigest()}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            for name in order:
                f.write(memoryview(tensors[name][2]).cast("B"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if is_chunk(path):
            st = path.stat()  # its name is the hash of the bytes just written
            _VERIFIED.add((str(path), st.st_ino, st.st_size))
    finally:
        tmp.unlink(missing_ok=True)
    return 8 + len(raw) + offset


def read_info(metadata: dict) -> dict | None:
    raw = metadata.get(META_KEY)
    if not raw:
        return None
    try:
        info: dict[str, Any] = json.loads(raw)
        info["axes"] = {str(k): int(v) for k, v in info["axes"].items()}
        info["ids"] = [str(c) for c in info["ids"]]
        info["n"] = int(info["n"])
        # arrays that run at their own row rate: {name: (tokens per row, rows)}. A reader that does not know this
        # field pieces the same arrays out at n rows and the lengths do not add up, so it refuses the file.
        info["rates"] = {
            str(k): (int(v[0]), int(v[1]))
            for k, v in (info.get("rates") or {}).items()
            if len(v) == 2
        }
        return info
    except (TypeError, ValueError, KeyError):
        return None


def _span(path: Path) -> tuple[int | None, int | None, str]:
    """(size, size its own header demands, a log line) of a safetensors file; None for what could not be read."""
    try:
        st = path.stat()
    except OSError as exc:
        return None, None, f"{path.name}: {type(exc).__name__} {exc.strerror or exc}"
    want = None
    try:
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        end = max(
            (
                int(v["data_offsets"][1])
                for k, v in header.items()
                if k != "__metadata__" and isinstance(v, dict)
            ),
            default=0,
        )
        want = 8 + hlen + end
    except (OSError, struct.error, ValueError, KeyError, TypeError, IndexError):
        pass
    age = max(0.0, time.time() - st.st_mtime)
    return (
        st.st_size,
        want,
        f"{path.name}: size={st.st_size} header_wants={want} ino={st.st_ino} age={age:.1f}s",
    )


def read_failure_report(
    directory: Path, path: Path, metadata: dict | None = None
) -> str:
    """Everything a failed lazy read can be attributed from: the checkpoint and each chunk file it references (existence,
    size against its header, inode, age) and the process's open files against its limit."""
    lines = [_span(path)[2]]
    info = read_info(metadata) if metadata else None
    if info is None and path.exists():
        try:
            with open(path, "rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                meta = json.loads(f.read(hlen)).get("__metadata__") or {}
            info = read_info(meta)
        except (OSError, struct.error, ValueError):
            info = None
    bad = 0
    for cid in info["ids"] if info else ():
        size, want, line = _span(chunk_path(directory, cid))
        if size is None or size != want:
            bad += 1
            lines.append("  chunk " + line)
    if info:
        lines.append(f"  {len(info['ids'])} chunk(s) referenced, {bad} not whole")
    try:
        import resource

        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        lines.append(f"  open files {len(os.listdir('/dev/fd'))} of soft limit {soft}")
    except (OSError, ValueError, ImportError):
        pass
    return "\n".join(lines)


# chunks whose bytes were hashed against their name in this process: (path, inode, size)
_VERIFIED: set[tuple[str, int, int]] = set()


def damaged(
    path: Path, *, cancel=None, progress=None, strict=False
) -> os.stat_result | None:
    """The stat of the file when it was read and does not hold the bytes its name (a chunk) or its header's hash
    (a checkpoint file) says; None when it is whole, carries no hash, is missing or unreadable (an unplugged drive
    is not damage)."""
    try:
        seen = path.stat()
        ok = (
            _proof(
                path,
                path.name[len(PREFIX) : -len(SUFFIX)],
                None,
                cancel=cancel,
                progress=progress,
            )
            if is_chunk(path)
            else _data_matches(path, cancel=cancel, progress=progress)
        )
    except OSError:
        if strict:
            raise
        return None
    return None if ok else seen


def _data_matches(path: Path, *, cancel=None, progress=None) -> bool:
    """False only for a file that carries a data hash its data does not have (a broken header is the restore's to
    report)."""
    import xxhash

    with open(path, "rb") as f:
        try:
            (hlen,) = struct.unpack("<Q", f.read(8))
            meta = json.loads(f.read(hlen)).get("__metadata__") or {}
            want = meta.get(DATA_HASH)
        except (struct.error, ValueError, AttributeError, OverflowError):
            return True
        if want is None:
            return True
        data_hash = xxhash.xxh3_128()
        buf = bytearray(4 << 20)
        view = memoryview(buf)
        while n := f.readinto(view):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("prefetch cancelled")
            data_hash.update(view[:n])
            if progress is not None:
                progress(n)
    return bool(data_hash.hexdigest() == want)


def remove_if_same(path: Path, seen: os.stat_result) -> bool:
    """Delete ``path`` only if it is still the file ``seen`` was taken from. A store may rewrite a damaged file
    under the same name at any moment, so the name is moved aside first (atomic) and what was moved is looked at;
    a newer file is put back."""
    aside = path.with_name(f"{path.name}.damaged.tmp")
    try:
        os.rename(path, aside)
        same = aside.stat().st_ino == seen.st_ino
        if not same:
            with contextlib.suppress(FileExistsError):
                os.link(aside, path)
        aside.unlink()
    except OSError:
        return False
    return same


def chunk_usable(path: Path, cid: str, reads: list[int] | None = None) -> bool:
    """True when the chunk file may be referenced again: whole by its own header, and holding the bytes its name
    says. A truncated or corrupt chunk that merely exists must be written again.

    Only its bytes prove the content, so a chunk this process did not write is read once; ``reads`` (one-element
    counter) limits how many such reads one store makes, the rest pass on their header and are read by later
    stores. A rewrite replaces the file of the same name, so a late find still repairs every checkpoint."""
    try:
        return _proof(path, cid, reads)
    except OSError:
        return False


def _proof(
    path: Path, cid: str, reads: list[int] | None, *, cancel=None, progress=None
) -> bool:
    try:
        with open(path, "rb") as f:
            st = os.fstat(f.fileno())
            (hlen,) = struct.unpack("<Q", f.read(8))
            if hlen > st.st_size:
                return False
            header = json.loads(f.read(hlen))
            header.pop("__metadata__", None)
            end = max((int(v["data_offsets"][1]) for v in header.values()), default=0)
            if st.st_size != 8 + hlen + end:
                return False
            key = (str(path), st.st_ino, st.st_size)
            if key in _VERIFIED:
                return True
            if reads is not None:
                if reads[0] <= 0:
                    return True
                reads[0] -= 1
            import xxhash

            h = xxhash.xxh3_128()
            data_start = 8 + hlen
            buf = bytearray(4 << 20)
            view = memoryview(buf)
            for name in sorted(header):
                v = header[name]
                h.update(json.dumps([name, v["dtype"], v["shape"]]).encode())
                start, stop = map(int, v["data_offsets"])
                if not 0 <= start <= stop <= end:
                    return False
                f.seek(data_start + start)
                remaining = stop - start
                while remaining:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("prefetch cancelled")
                    n = f.readinto(view[: min(remaining, len(view))])
                    if not n:
                        return False
                    h.update(view[:n])
                    if progress is not None:
                        progress(n)
                    remaining -= n
            ok = bool(h.hexdigest() == cid)
    except (struct.error, ValueError, KeyError, TypeError, AttributeError):
        return False
    if ok:
        _VERIFIED.add(key)
    elif reads is not None:
        reads[0] += (
            1  # damage found: the write path must find it again, not pass it on its header
        )
    return ok


class ChunkLineage:
    """Chunk ids by the token prefix they cover (RAM only, bounded).

    K/V rows below a checkpoint's length never change, so a later checkpoint of the same conversation holds
    byte-identical rows in the chunks its prefix covers: the id of chunk ``k`` is remembered under a key that hashes
    ``token_ids[:(k+1)*CHUNK_TOKENS]`` with the extra hash and the chunked arrays' layout, and the next store reuses
    it without hashing the bytes. The caller verifies the last reused chunk against its bytes."""

    def __init__(self, max_entries: int = 8192) -> None:
        self.lock = threading.Lock()
        self.max_entries = max_entries
        self.by_key: dict[bytes, str] = {}
        self.keys_of: dict[str, set[bytes]] = {}

    @staticmethod
    def keys(token_ids, extra_hash: int, layout: Any, n_chunks: int) -> list[bytes]:
        """Key of chunk ``k`` for ``k < n_chunks``: a running hash over the tokens up to its end."""
        import hashlib

        h = hashlib.blake2b(digest_size=16)
        h.update(json.dumps([int(extra_hash), layout, CHUNK_TOKENS]).encode())
        out = []
        for k in range(n_chunks):
            h.update(
                np.asarray(
                    token_ids[k * CHUNK_TOKENS : (k + 1) * CHUNK_TOKENS], dtype=np.int64
                ).tobytes()
            )
            out.append(h.copy().digest())
        return out

    def get(self, key: bytes) -> str | None:
        with self.lock:
            cid = self.by_key.pop(key, None)
            if cid is not None:
                self.by_key[key] = cid  # most recently used last
            return cid

    def put(self, key: bytes, cid: str) -> None:
        with self.lock:
            old = self.by_key.pop(key, None)
            if old is not None and old != cid:
                self.keys_of.get(old, set()).discard(key)
            self.by_key[key] = cid
            self.keys_of.setdefault(cid, set()).add(key)
            while len(self.by_key) > self.max_entries:
                k = next(iter(self.by_key))
                c = self.by_key.pop(k)
                self.keys_of.get(c, set()).discard(k)

    def forget_chunk(self, cid: str) -> None:
        """The chunk file is gone (evicted, quarantined, unreferenced): no key may point at it."""
        with self.lock:
            for k in self.keys_of.pop(cid, set()):
                self.by_key.pop(k, None)

    def forget_key(self, key: bytes) -> None:
        with self.lock:
            cid = self.by_key.pop(key, None)
            if cid is not None:
                self.keys_of.get(cid, set()).discard(key)


class ChunkRefs:
    """Which checkpoint file references which chunks; a chunk with no reference is deleted."""

    def __init__(self) -> None:
        # lock order: yunshu_engine/apc_locks.py (never tell the disk budget anything while holding this)
        self.lock = threading.RLock()
        self.by_file: dict[Path, list[str]] = {}
        self.counts: Counter[str] = Counter()
        self.writing: set[Path] = set()
        # chunks a write in progress has found or written but not yet referenced: never deleted
        self.pending: Counter[str] = Counter()

    def set(self, path: Path, ids: list[str]) -> list[str]:
        """Point ``path`` at ``ids``; returns the chunks that lost their last reference."""
        with self.lock:
            old = self.by_file.get(path, [])
            self.by_file[path] = list(ids)
            self.counts.update(ids)
            return self._release(old)

    def drop(self, path: Path) -> list[str]:
        with self.lock:
            return self._release(self.by_file.pop(path, []))

    def _release(self, ids: list[str]) -> list[str]:
        freed = []
        for cid in ids:
            self.counts[cid] -= 1
            if self.counts[cid] <= 0:
                del self.counts[cid]
                freed.append(cid)
        return freed

    def files_of(self, cid: str) -> list[Path]:
        with self.lock:
            return [p for p, ids in self.by_file.items() if cid in ids]

    def referenced(self, cid: str) -> bool:
        with self.lock:
            return self.counts.get(cid, 0) > 0

    def pin(self, ids: list[str], present) -> bool:
        """Keep ``ids`` alive for a reader that will take them over several steps (a resumable restore): every chunk is
        checked with ``present(cid)`` and pinned in one step under the lock that ``_delete_chunks`` holds around its
        unlink, so a chunk is either still there and pinned, or the whole pin is refused (nothing stays pinned). The pin
        is the ``pending`` count a write in progress uses: ``_delete_chunks`` and ``_evict_chunk`` both honour it."""
        with self.lock:
            if not all(present(cid) for cid in ids):
                return False
            for cid in ids:
                self.pending[cid] += 1
            return True

    def unpin(self, ids: list[str]) -> list[str]:
        """Release a pin; returns the chunks nothing references any more (their checkpoint went while they were pinned):
        the caller deletes them."""
        orphans = []
        with self.lock:
            for cid in ids:
                self.pending[cid] -= 1
                if self.pending[cid] <= 0:
                    del self.pending[cid]
                    if self.counts.get(cid, 0) <= 0:
                        orphans.append(cid)
        return orphans
