"""A single physical disk serves all queued conversations at its aggregate rate."""

import concurrent.futures
from types import SimpleNamespace

from yunshu_engine import apc_prefetch as ap


class _QueuedPool:
    def submit(self, *args):
        return concurrent.futures.Future()


def test_four_eight_gib_reads_share_one_600_mib_disk(tmp_path, monkeypatch):
    # Keep workers out of the deterministic fake clock; deliver physical disk
    # bytes to the two active coordinators in 50 ms ticks.
    monkeypatch.setattr(ap, "_ReadPool", lambda *args: _QueuedPool())
    now = [100.0]
    monkeypatch.setattr(ap.time, "perf_counter", lambda: now[0])
    p = ap.DiskPrefetcher()

    class File:
        def stat(self):
            return SimpleNamespace(st_size=8 << 30)

    paths = [File() for i in range(4)]
    owners = [{"files": [path]} for path in paths]
    for path, owner in zip(paths, owners, strict=True):
        assert not p.ready([path], owner=owner, compute_s=34)
    decisions = {}
    for tick in range(1, 1200):
        now[0] = 100 + tick * 0.05
        active = [
            s
            for s in p._progress.values()
            if not s.cancel.is_set() and s.delivered < s.total
        ][:2]
        for s in active:
            amount = min(
                s.total - s.delivered, int(600 * (1 << 20) * 0.05 / len(active))
            )
            s.deliver(amount, now[0])
            # The production delivery callback updates the disk-wide counter.
            p._disk_progress.deliver(amount, now[0])
        for key, state in p._progress.items():
            if state.delivered >= state.total and not p._jobs[key][0].done():
                p._jobs[key][0].set_result(state.delivered)
        for i, (path, owner) in enumerate(zip(paths, owners, strict=True)):
            if i not in decisions and p.ready([path], owner=owner, compute_s=34):
                decisions[i] = (now[0] - 100, bool(owner.get("bypass")))
        if len(decisions) == 4:
            break
    # The first pair finishes at 27.31 s. Waiting for either tail costs more
    # than computing; discover that from the queued bytes during calibration.
    assert not decisions[0][1] and not decisions[1][1], decisions
    assert all(decisions[i][1] and decisions[i][0] < 10 for i in (2, 3)), decisions
