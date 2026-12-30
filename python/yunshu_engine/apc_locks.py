"""The one order of the prefix cache's locks: a thread that holds one takes only locks that come LATER in ``ORDER``.

Two locks taken in both orders stop two threads for good (the disk budget and the chunk references did: ``enforce`` holds
the budget lock and takes the chunk lock to evict, ``_delete_chunks`` held the chunk lock and told the budget). ``tests/unit/
test_apc_lock_order.py`` runs the paths and fails on any pair against this order; a new cache lock is added here.

The caches of two models: a store in one may drop checkpoints of another (``apc/shared_budget.py``). It asks with none of its
own locks held, so no lock of one cache is ever taken under a lock of another.
"""

from __future__ import annotations

ORDER = (
    "persist",  # manager._persist_lock: the postponed-write list; held across a queueing decision
    "manager",  # manager.lock: the RAM tier's tables
    "plock",  # manager._plock: hit and retention bookkeeping
    "quarantine",  # SpillDiskStore._quarantines: which keys may not be published; held while a refused file is removed
    "budget",  # DiskBudget._lock: the SSD root's file table; held across an eviction
    "chunk_refs",  # ChunkRefs.lock: which checkpoint references which chunk; never tell the budget while holding it
    "lineage",  # the chunk lineage memo
    "in_flight",  # DiskBlockStore._in_flight_lock: files being written
    "index",  # DiskBlockStore._index_lock: hash -> file
    "handoff",  # outstanding eviction handoffs
    "serve",  # payloads served from the writer's memory
    "meta_parse",  # the header parse cache
    # leaf locks: nothing else is taken while one of these is held
    "hold",  # DiskBudget._hold_lock: files a restore will read
    "lease",  # TieredDiskStore._lease_lock: read leases and deferred deletes
    "file_tier",  # FileTier._lock
    "profiles",  # ProfileStore._lock
    "warm",  # the WARM tier
    "prefetch",  # the prefetch thread's table; held while a read is handed to the pool
    "read_pool",  # the read pool's queue
    "cache_check",  # the cache checker
    "registry",  # disk_budget._REG_LOCK: one budget per root
    "shares",  # SharedBudget._lock: which caches share the RAM budget
    "written_bytes",  # SpillDiskStore: the count of published bytes; the budget is told after it is released
)

# module -> the locks it creates, one name per ``threading.Lock`` / ``RLock`` / ``Condition`` call in it
SITES: dict[str, tuple[str, ...]] = {
    "apc_manager.py": (
        "quarantine",
        "handoff",
        "serve",
        "meta_parse",
        "plock",
        "persist",
        "written_bytes",
    ),
    "apc_chunks.py": ("lineage", "chunk_refs"),
    "apc_storage.py": ("profiles", "file_tier", "lease"),
    "apc_warm.py": ("warm",),
    "apc_prefetch.py": ("read_pool", "prefetch"),
    "apc_cache_check.py": ("cache_check",),
    "apc/disk_budget.py": ("budget", "hold", "registry"),
    "apc/shared_budget.py": ("shares",),
}


def rank(name: str) -> int:
    return ORDER.index(name)
