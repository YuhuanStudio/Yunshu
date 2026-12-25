"""Encoded media features kept by content, so a turn encodes only its new images and audio clips (SPEC-90).

Audio clips (``audio_features``) share the store and its byte budget: an entry is a clip's rows of the prompt's
embeddings.

One entry is the vision tower's output for one image (merged tokens x out_hidden_size, evaluated). The store is
bounded in bytes (``default_bytes``, or ``YUNSHU_VISION_CACHE_GB``), least recently used first out, listed in the memory
ledger as evictable and given back first under pressure: an entry costs one tower pass to make again. Used on the MLX
thread only.

Entries are shared between requests, so neither side ever holds the stored array object itself: ``put`` and ``get``
hand out their own array over the same data, and an MLX write (``a[...] = x``, ``a += x``) rebinds only the array it
is applied to.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from . import engagement
from .request_tracker import may_keep


def default_bytes(out_hidden_size: int, total_memory: int) -> int:
    """Room for 64 screenshots of this model (a production screenshot is about 4600 merged tokens; a long agent turn
    carried 35), in 16-bit features, at most a fiftieth of the machine's memory."""
    images, tokens, item_bytes = 64, 4608, 2
    held = images * tokens * int(out_hidden_size) * item_bytes
    return min(held, total_memory // 50) if total_memory > 0 else held


def _own(array: Any) -> Any:
    """A separate array object over the same data."""
    return array.view(array.dtype)


class FeatureStore:
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._entries: OrderedDict[tuple, Any] = OrderedDict()
        self._bytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    def nbytes(self) -> int:
        return self._bytes

    def get(self, key: tuple, kind: str = "vision") -> Any:
        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        engagement.count(f"{kind}_feature_{'hit' if value is not None else 'miss'}")
        return None if value is None else _own(value)

    def put(self, key: tuple, value: Any) -> None:
        if not may_keep():
            return
        size = int(value.nbytes)
        old = self._entries.pop(key, None)
        if old is not None:
            self._bytes -= int(old.nbytes)
        if size > self.max_bytes:
            return
        self._entries[key] = _own(value)
        self._bytes += size
        while self._bytes > self.max_bytes:
            self._drop_oldest()

    def _drop_oldest(self) -> int:
        _, value = self._entries.popitem(last=False)
        self._bytes -= int(value.nbytes)
        return int(value.nbytes)

    def reclaim(self, want: int) -> int:
        """Give back at least ``want`` bytes, oldest first; the bytes freed."""
        freed = 0
        while self._entries and freed < want:
            freed += self._drop_oldest()
        return freed
