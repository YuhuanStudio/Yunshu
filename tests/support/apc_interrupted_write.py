"""Child killed by SPEC-157's test after a new chunk, before publication."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import mlx.core as mx

from tests.support.apc_manager_support import _cache
from tests.support.apc_write_behind_support import _disk_mgr
from yunshu_engine import apc_chunks
from yunshu_engine.apc_manager import _sequence_hash


def main():
    mx.set_default_device(mx.cpu)
    apc_chunks.CHUNK_TOKENS = 64
    m = _disk_mgr(Path(sys.argv[1]), persist_min_gain=64)
    m.disk.enable_chunks()
    ids = tuple(range(2000, 2256))
    assert m.disk.write_now(_sequence_hash(ids, 0, 16), ids, 0, _cache(256), True)
    replace = apc_chunks.os.replace
    new_chunks = 0

    def interrupted(src, dst):
        nonlocal new_chunks
        if apc_chunks.is_chunk(Path(dst)):
            new_chunks += 1
            if new_chunks == 2:
                print("MID_WRITE", flush=True)
                threading.Event().wait(60)
                raise AssertionError("parent did not kill child")
        return replace(src, dst)

    apc_chunks.os.replace = interrupted
    ids = tuple(range(2000, 2448))
    m.disk.write_now(_sequence_hash(ids, 0, 16), ids, 0, _cache(448), True)
    raise AssertionError("the write should have been interrupted")


if __name__ == "__main__":
    main()
