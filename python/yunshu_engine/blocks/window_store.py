"""Keep the DFlash drafter's context window across APC prefix hits.

The DFlash2 drafter reads the target's captured hidden states of the last
``context_window`` (about 2047) prompt positions. mlx-vlm's ``SpeculativePrefill`` builds them
only from the chunks one prefill call runs, so after an APC hit (KV restored, only the
suffix prefilled) the drafter starts with a handful of positions and drafts badly (8K code
warm: 3.7 instead of 5.2 commits/round). The target verifies every draft, so tokens are
unchanged; only acceptance suffers.

At each APC checkpoint store the window that ends exactly there, keyed by the checkpoint's
extra hash and token prefix; on a hit seed the new prefill's chunk list with it. A missing
window (evicted, other drafter) leaves the previous behaviour.

The RAM budget holds about two 32K windows, and an SSD-restored checkpoint (another process,
or evicted from RAM) had none: 32K decode after such a hit ran ~10% slower (tf110 1021h2,
prose 69.7 -> 62.9 tok/s, same tokens). With an APC disk tier the window that ends at the
prompt is also written beside it (``set_disk``), read back on a RAM miss.
"""

from __future__ import annotations

import collections
import hashlib
import logging
import threading
import uuid
from typing import Any

logger = logging.getLogger(__name__)

_STATE: dict[str, Any] = {"budget": 0}
DISK_CAP = 4 << 30  # bytes of windows kept on disk per namespace (~40 at 32K)
# disk store: directory, the volume's APC budget (its free-space reserve), the drafter tag
# (its target layers: the window is their captured states) and the writer thread
_DISK: dict[str, Any] = {"dir": None, "budget": None, "tag": None, "queue": None}
_STORE: collections.OrderedDict = collections.OrderedDict()
_QUARANTINE_LOCK = threading.RLock()
_WRITE_EPOCHS: dict = {}
_STATS = {
    "stored": 0,
    "seeded": 0,
    "evicted": 0,
    "missed": 0,
    "disk_written": 0,
    "disk_read": 0,
    "disk_skipped": 0,
}


def key_for(extra_hash: int, token_ids, target: str | None = None) -> tuple:
    """``target`` (with ``extra_hash`` from ``target_salt``) lets an unload drop only that model's windows."""
    import numpy as np

    from yunshu_engine import hit_stages
    from yunshu_engine.prompt_ids import ids_array

    with hit_stages.stage("hash"):
        arr = ids_array(token_ids, remember=False)
        if arr is not None:
            arr = arr.astype(np.int64, copy=False)  # the key's bytes are int64 ids
        else:
            arr = np.asarray(list(token_ids), dtype=np.int64)
        return (
            int(extra_hash),
            len(arr),
            hashlib.blake2b(arr.tobytes(), digest_size=16).digest(),
            target,
        )


def target_salt(lm, capture_ids, extra_hash: int) -> int:
    """``extra_hash`` bound to the target model and the layers its drafter captures: a window is that model's hidden
    states, and the store is shared by every loaded engine. The engine names the target by its checkpoint
    fingerprint (stable across restarts, for the disk windows); a model nobody named gets a random name once
    (never ``id()``, which a later model can be given)."""
    target = getattr(lm, "_yunshu_window_target", None)
    if not isinstance(target, str):
        target = lm._yunshu_window_target = uuid.uuid4().hex
    mix = f"{int(extra_hash)}:{target}:{tuple(capture_ids)}"
    return (
        int.from_bytes(hashlib.blake2b(mix.encode(), digest_size=8).digest(), "big")
        >> 1
    )


def resident_bytes() -> int:
    return sum(nb for _, nb in _STORE.values())


def stats() -> dict:
    return {**_STATS, "entries": len(_STORE), "bytes": resident_bytes()}


def clear() -> None:
    _STORE.clear()
    _STATE.pop("decode_tail", None)


def invalidate(keys) -> None:
    """Drop exact window keys; stale queued/active writes cannot republish them."""
    with _QUARANTINE_LOCK:
        paths = set()
        for key in keys:
            _STORE.pop(key, None)
            path = _disk_path(key)
            if path is None:
                continue
            paths.add(path)
            _WRITE_EPOCHS[path] = _WRITE_EPOCHS.get(path, 0) + 1
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(path.suffix + ".quarantined").touch()
            path.unlink(missing_ok=True)
        q = _DISK["queue"]
        if q is not None:
            with q.mutex:
                removed = [item for item in q.queue if item[0] in paths]
                q.queue = collections.deque(
                    item for item in q.queue if item[0] not in paths
                )
                q.unfinished_tasks -= len(removed)
                if q.unfinished_tasks == 0:
                    q.all_tasks_done.notify_all()
                q.not_full.notify_all()


def drop(targets: set[str]) -> None:
    """Forget the windows of these target models and the pending decode tail (call it on the MLX thread)."""
    for key in [k for k in _STORE if k[3] in targets]:
        del _STORE[key]
    _STATE.pop("decode_tail", None)


def set_budget(nbytes: int) -> None:
    _STATE["budget"] = int(nbytes)
    _trim()


def _trim() -> None:
    while _STORE and resident_bytes() > _STATE["budget"]:
        _STORE.popitem(last=False)
        _STATS["evicted"] += 1


def put(key: tuple, layers: list, nbytes: int) -> bool:
    if nbytes > _STATE["budget"]:
        return False
    _STORE.pop(key, None)
    _STORE[key] = (layers, nbytes)
    _STATS["stored"] += 1
    _trim()
    return key in _STORE


def get(key: tuple):
    hit = _STORE.get(key)
    if hit is None:
        layers = _disk_get(key)
        if layers is None:
            _STATS["missed"] += 1
            return None
        nbytes = sum(int(x.nbytes) for x in layers)
        if nbytes <= _STATE["budget"]:
            put(key, layers, nbytes)
        return layers
    _STORE.move_to_end(key)
    return hit[0]


# -- disk store ----------------------------------------------------------------------


def set_disk(directory, budget=None, tag=None) -> None:
    """Keep prompt-end windows under ``directory`` (None: RAM only). ``budget`` is the
    volume's APC DiskBudget (its free-space reserve applies); ``tag`` names the drafter's
    captured layers and is part of every file name."""
    from pathlib import Path

    _DISK["dir"] = None if directory is None else Path(directory)
    _DISK["budget"] = budget
    if tag is not None:
        _DISK["tag"] = tag


def set_tag(tag) -> None:
    _DISK["tag"] = tag


def _disk_path(key: tuple):
    directory, tag = _DISK["dir"], _DISK["tag"]
    if directory is None or tag is None:
        return None
    name = hashlib.blake2b(
        repr((tag, key[0], key[1])).encode() + key[2], digest_size=16
    )
    return directory / f"{name.hexdigest()}.bf16.npy"


def persist(key: tuple) -> bool:
    """Write the RAM window under ``key`` to disk (the prompt-end one; called by the APC
    store). The copy to host memory runs here, on the MLX thread; the file write runs on a
    writer thread."""
    path = _disk_path(key)
    hit = _STORE.get(key)
    if path is None or hit is None:
        return False
    import mlx.core as mx
    import numpy as np

    layers = hit[0]
    if any(x.dtype != mx.bfloat16 for x in layers):
        return False
    budget = _DISK["budget"]
    nbytes = hit[1]
    if budget is not None and not budget.allow_write(nbytes):
        _STATS["disk_skipped"] += 1
        return False
    stacked = mx.stack(layers).view(mx.uint16)
    mx.eval(stacked)
    host = np.array(stacked, copy=True)
    with _QUARANTINE_LOCK:
        path.with_suffix(path.suffix + ".quarantined").unlink(missing_ok=True)
        _writer().put((path, host, _WRITE_EPOCHS.get(path, 0)))
    return True


def _writer():
    import queue
    import threading

    q = _DISK["queue"]
    if q is None:
        q = _DISK["queue"] = queue.Queue()
        threading.Thread(target=_write_loop, args=(q,), daemon=True).start()
    return q


def _write_loop(q) -> None:
    import numpy as np

    while True:
        path, host, epoch = q.get()
        try:
            with _QUARANTINE_LOCK:
                if epoch != _WRITE_EPOCHS.get(path, 0):
                    continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                np.save(f, host)
            with _QUARANTINE_LOCK:
                if epoch != _WRITE_EPOCHS.get(path, 0):
                    tmp.unlink(missing_ok=True)
                    continue
                tmp.replace(path)
            _STATS["disk_written"] += 1
            budget = _DISK["budget"]
            if budget is not None:
                budget.note_written(path)
            _disk_trim(path.parent)
        except Exception:  # the window is an optimisation only
            logger.debug("drafter window write failed", exc_info=True)
        finally:
            q.task_done()


def _disk_trim(directory) -> None:
    files = sorted(directory.glob("*.bf16.npy"), key=lambda f: f.stat().st_mtime)
    total = sum(f.stat().st_size for f in files)
    while files and total > DISK_CAP:
        oldest = files.pop(0)
        total -= oldest.stat().st_size
        oldest.unlink(missing_ok=True)


def _disk_get(key: tuple):
    path = _disk_path(key)
    if path is None:
        return None
    with _QUARANTINE_LOCK:
        if path.with_suffix(path.suffix + ".quarantined").exists():
            path.unlink(missing_ok=True)
            return None
    if not path.exists():
        return None
    import os

    import mlx.core as mx
    import numpy as np

    try:
        host = np.load(path)
        stacked = mx.array(host).view(mx.bfloat16)
        os.utime(path)  # recently used: the trim keeps it
    except Exception:
        logger.debug("drafter window read failed", exc_info=True)
        return None
    _STATS["disk_read"] += 1
    return [stacked[i] for i in range(int(stacked.shape[0]))]


def flush() -> None:
    """Wait for queued window writes (tests, shutdown)."""
    q = _DISK["queue"]
    if q is not None:
        q.join()


# -- decode window (YUNSHU_NEXT_TURN_PREFILL=decode) --------------------------------------


class DecodeTail:
    """The drafter's context window as a reply decodes: the target's captured states of the
    last ``keep`` committed positions (the prompt window, then every round's accepted path).
    The reply's decode cache is stored with the window that ends at it, so the follow-up
    turn drafts with its whole context instead of only its few new positions (turn 2 of a
    1K conversation: 26 positions, half the acceptance)."""

    def __init__(self, hidden, kv_len: int, keep: int, layers: int):
        self.parts = [hidden]
        self.end = int(kv_len)  # absolute position after the newest row
        self.keep = int(keep)
        self.layers = int(layers)
        self._since_trim = 0

    def add(self, captured, rows: int) -> None:
        self.parts.append(captured)
        self.end += int(rows)
        self._since_trim += 1
        if self._since_trim >= 64:
            self.trim()

    def trim(self):
        import mlx.core as mx

        self._since_trim = 0
        window = (
            mx.concatenate(self.parts, axis=1) if len(self.parts) > 1 else self.parts[0]
        )
        if int(window.shape[1]) > self.keep:
            window = window[:, -self.keep :]
        mx.async_eval(window)
        self.parts = [window]
        return window


def finish_decode(tail: DecodeTail | None) -> None:
    """End (or start) of a reply's rounds: hold its window for ``store_decode_window``."""
    _STATE["decode_tail"] = tail


def take_decode_tail():
    """The finished reply's window, handed to a deferred decode-cache store (the next
    request's rounds would otherwise reset it)."""
    return _STATE.pop("decode_tail", None)


def store_decode_window(
    token_ids, extra_hash: int, tail=None, target: str | None = None
) -> bool:
    """Store the finished reply's window under its decode cache's key; its end must be
    exactly the cache's length. ``tail``: one taken earlier with ``take_decode_tail``."""
    if tail is None:
        tail = _STATE.pop("decode_tail", None)
    if tail is None or _STATE["budget"] <= 0 or tail.end != len(token_ids):
        return False
    import mlx.core as mx

    combined = tail.trim()
    if int(combined.shape[-1]) % tail.layers:
        return False
    layers = list(mx.split(combined, tail.layers, axis=-1))
    mx.async_eval(layers)
    return put(
        key_for(extra_hash, token_ids, target),
        layers,
        sum(int(x.nbytes) for x in layers),
    )
